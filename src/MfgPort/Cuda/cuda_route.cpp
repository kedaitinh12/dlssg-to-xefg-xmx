// Ported from MFG-Unlocker source/native/xess/cuda/cuda_route.cpp, MIT licensed, see NOTICE.md.
#include "cuda_route.h"
#include "../../Plugin.h"
#include "../ProviderDescriptors.h"
#include "../OpticalD3d12.h"
#include "CudaPolicy.h"
#include "../Wmma/wmma_route.h"
#include "../Dp4aNetworkPort.h"
#include "../WarpTimes.h"
#include "xefg_cuda_params.h"
#include "CudaChain.h"
#include "ListTables.h"
#include "pipeline_blob_cache.h"
#include "../../MfgKernels.h"
#include "../../Util.h"
#include "../AdapterIdentity.h"
#include "AdapterDiscovery.h"
#include "../Sha256.h"
#include "../FallbackFlowScalePolicy.h"
#include "../SplatPaddedPolicy.h"
#include "OverlayNative.h"
#include "../../vulkan/VulkanPolicy.h"
#include "../../xmx/XmxPasses.h"
#include "../../VulkanRuntime.h"
#include <dxgi1_4.h>
#include <intrin.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <span>
#include <string_view>
#include <iterator>
#include <utility>
#include <vector>

namespace xefg_cuda
{
namespace
{
using Microsoft::WRL::ComPtr;

#if defined(_MSC_VER)
#define XEFG_CUDA_NOINLINE __declspec(noinline)
#else
#define XEFG_CUDA_NOINLINE __attribute__((noinline))
#endif

// ---- the layer table ------------------------------------------------------------------------------
// One entry per Intel program the kernels reproduce byte for byte (tests/xess_cuda; research
// build\cubin-bench-20261014 and build\vk-layer-port-20261008). The SHA-256 is of the DXIL container
// the provider passes to CreateComputePipelineState: the 11 U-Net programs and 2 flow programs from
// libxess_fg 3.0.2 (the same bytes in OptiScaler's provider, and byte for byte the 13 Intel programs of
// libxess_fg 1.3.4.95 too, tools/CheckXeFgBuild.py decodes a build's programs and compares them), and 4 of
// RTXMFG's embedded ported flow programs (xess-programs/programs). Every program binds root parameter 0 = table (t0, [t4,] u0),
// 1 = table (t1, t2, t3), 2 = root constants b0. unet.1: five layers also match RTXMFG's own program
// (xess/port/unet_conv.hlsl, the pins in xess/generate_xess_shaders.py), which ShaderPort puts in place of
// Intel's: same root signature, same Dispatch, byte-identical output.
enum class Family : uint8_t { Pool, Decoder, Flow };
constexpr const char* kKernels[] = {"L_aa016078", "L_198d6bf8", "L_dcd8becf", "L_efbe3788", "L_50f0c205", "L_a3c3caa1",
    "L_9481d452", "L_06e97933", "L_3ed03daf", "L_748b0baf", "L_cb391582", "L_fc1b8a04", "L_3459485", "L_3452733",
    "L_flow16_acc17", "L_3453044"};
constexpr uint32_t kFlowConstants = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 9) | (1u << 10);
struct Layer
{
    LayerInfo info;
    uint8_t kernel;            // index into kKernels
    Family family;
    uint16_t intelW, intelH;   // output positions per Intel thread group (x, y)
    uint16_t groupsZ;          // the Intel Dispatch's z
    uint16_t tileW, tileH;     // kernel tile (output positions)
    uint16_t gridZ;            // kernel grid z
    uint32_t constants;        // root constant words the program reads (mask)
    // psorefused.1: the byte sizes of the program and of the own program (0: none). A program of any other size cannot
    // have the layer's SHA-256, so the route hashes only these sizes, whoever creates the pipeline.
    uint32_t bytes, ownBytes;
};
constexpr Layer kLayers[] = {
    {{"aa016078", "8c2efb9e955f39379a91887ed3d90412c4b7ae2c142a874e3da5f699de197f7c", "L_aa016078",
        "ce847b58086ce7e9d25f7d8b90e989247cd4582226506d9552112f1ef4130643"}, 0, Family::Pool, 16, 16, 1, 8, 16, 1, 0, 47728, 92932},
    {{"198d6bf8", "aac1354a8004fe0aae02947a372f622a84b8d61c1691fc77d7fddedaf74ad36b", "L_198d6bf8"}, 1, Family::Pool, 4, 16, 1, 8, 8, 1, 0, 53304, 0},
    {{"dcd8becf", "ba5c8b9ea1aa3aa3ce12acb4c2ff4c7c32d2bccab304c539246ad83f737523a0", "L_dcd8becf"}, 2, Family::Pool, 4, 8, 1, 8, 16, 2, 0, 54196, 0},
    {{"efbe3788", "40e159414d5b839ba7e0e07cbf8ff4ef425ee026c216b2928ef3bb6dd0e20d40", "L_efbe3788",
        "efa8da5ef5f90c62b789b0fed8e77e2ce043e558d164cc552ca7fb9127cedb00"}, 3, Family::Pool, 8, 4, 1, 8, 8, 4, 0, 54224, 54388},
    {{"50f0c205", "fea66ef764b267613725fd37be22dc279b23280ffa132e53c285a798ac27df5e", "L_50f0c205"}, 4, Family::Pool, 16, 16, 1, 16, 4, 4, 0, 56256, 0},
    {{"a3c3caa1", "51f5754a8f4dd34791351f2156f121c4cf119a5fae63bce76266a66b7a097d9a", "L_a3c3caa1"}, 5, Family::Pool, 16, 8, 1, 16, 8, 1, 0, 56280, 0},
    {{"9481d452", "8cffea0f51779e7ddea756043802e9635d6b853d6aee2176ffb1f25a605750c0", "L_9481d452"}, 6, Family::Pool, 8, 8, 1, 16, 16, 1, 0, 28764, 0},
    {{"06e97933", "3cdf1a4746fc91bf161f320e0256dbbccc954e774add6ac53caf50b7d1be69f7", "L_06e97933"}, 7, Family::Pool, 8, 8, 1, 16, 16, 1, 0, 35316, 0},
    {{"3ed03daf", "01c8beac27d3f3f82ecba8f3dc2d9d8b60d4c175a41df3c24a24e8643f5578f5", "L_3ed03daf",
        "9900c30febf95bfa81b4da1178e5773863116beba4d3f032897da4254b6d8926"}, 8, Family::Decoder, 16, 32, 1, 16, 16, 1, 3, 35852, 37760},
    {{"748b0baf", "8291bbc36b1100b07d0788f35a3a9fadfbfcc2267ff0ccb7afb114d76f5d69fe", "L_748b0baf",
        "e78063f97ad2c0913412f07589cd17d0f2a6ebeeb6edd70647a69cca6b6a02bf"}, 9, Family::Decoder, 8, 16, 1, 16, 8, 1, 3, 57376, 38104},
    {{"cb391582", "a60f7488872a675d66afd2bec02b0b89e3cc38c1c4ed1d25d745a7b2fe677412", "L_cb391582",
        "7a29fbf311cd8dee5b8c1cfdadf31ee983092a512cf9c10845a079b457eb62a9"}, 10, Family::Decoder, 32, 8, 1, 16, 16, 1, 3, 57372, 38124},
    {{"fc1b8a04", "8c1d7667722c8692b376ed7511723b5e58efd61d4a4b8c4b61a1233f75df76ee", "L_fc1b8a04"}, 11, Family::Flow, 8, 8, 28, 16, 8, 7, kFlowConstants, 13704, 0},
    {{"3459485", "51667b6d9955036a10cbd4e363881252de8ca5d3b6f210a7a3ee6cab719629a6", "L_3459485",
        "8c4a23058529dd0f5a7aab90c42d9d9e50cb0d13d261031d783b11b3f81562bb"}, 12, Family::Flow, 8, 8, 28, 16, 8, 7, kFlowConstants, 15948, 14264},
    {{"3452733", "f4aa535a6fc74410ae8b684eb881b9fd511c6a1ac1c784cc95bd8f7fd8ea0f61", "L_3452733",
        "3577b7537200e869aff122f06d1ff9310f07b67b351931b685451de616c6496d"}, 13, Family::Flow, 8, 8, 28, 16, 8, 7, kFlowConstants, 15948, 14264},
    {{"55e5d6b9", "09887269759ef4d7588315f29e71126c899fde79f9edb336eedd598c662d4aea", "L_flow16_acc17"}, 14, Family::Flow, 8, 8, 4, 16, 8, 2, kFlowConstants, 23912, 0},
    {{"34517926", "1bebcab193714ee264da7dc0a96e313d74ad4c71017fdea5314c8b07f6b56394", "L_flow16_acc17",
        "6acf82efd2a0c95c342a154f1f13cc8dc8450bcef6044175b3c91b17e21bedc0"}, 14, Family::Flow, 8, 8, 4, 16, 8, 2, kFlowConstants, 26164, 23028},
    {{"3453044", "13abff5d769ef56f99cb9ee7825968872e28395d77a6d344053c06cb08b8064c", "L_3453044",
        "c8b778ce1332e0f4f0c31b6985a4f77f88d01305602e932f78dac0157a7de840"}, 15, Family::Flow, 8, 8, 4, 16, 8, 2, kFlowConstants, 26164, 23028},
};
constexpr bool LayerSizes()
{
    for (const auto& layer : kLayers)
        if (!layer.bytes || bool(layer.ownBytes) != bool(layer.info.ownSha256)) return false;
    return true;
}
static_assert(LayerSizes(), "every program has a size, and every own program (only those) has one");
constexpr std::array<LayerInfo, std::size(kLayers)> MakeInfos()
{
    std::array<LayerInfo, std::size(kLayers)> out{};
    for (size_t i = 0; i < std::size(kLayers); ++i) out[i] = kLayers[i].info;
    return out;
}
constexpr auto kLayerInfos = MakeInfos();

// ---- NVAPI: the System32 dispatcher and driver-owned code only ----------------------------------------
using NvQuery = void*(__cdecl*)(uint32_t);
using NvInitialize = int(__cdecl*)();
using NvCreate = int(__cdecl*)(ID3D12Device*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, const char*, void**);
using NvLaunch = int(__cdecl*)(ID3D12GraphicsCommandList*, void*, uint32_t, uint32_t, uint32_t, const void*, uint32_t);
using NvDestroy = int(__cdecl*)(ID3D12Device*, void*);
struct DescriptorObject
{
    size_t structSizeIn, structSizeOut;
    ID3D12Device* device;
    int type;
    D3D12_CPU_DESCRIPTOR_HANDLE descriptor;
    uint64_t handle;
};
static_assert(sizeof(DescriptorObject) == 48 && offsetof(DescriptorObject, descriptor) == 32);
using NvDescriptorObject = int(__cdecl*)(DescriptorObject*);
constexpr int kSurfaceObject = 0, kTextureObject = 1;
// NVAPI R615 interface ids (nvapi_interface.h).
constexpr uint32_t kIdInitialize = 0x0150e828, kIdCreate = 0x1dc7261f, kIdLaunch = 0x5c52bb86,
    kIdDestroy = 0x7fb785ba, kIdDescriptorObject = 0x0ddac234;
struct Nvapi { NvInitialize initialize{}; NvCreate create{}; NvLaunch launch{}; NvDestroy destroy{}; NvDescriptorObject object{}; };

// cudafault.1 (Ghost of Tsushima, RTX 2060, 22 Oct): the driver faulted inside NvAPI's cubin create (an access violation
// in nvcuda64.dll) and nothing caught it, since the C++ handlers here do not see SEH, so the game exited. These calls
// run behind an SEH frame: a fault fails the call with kNvFault and keeps its exception code, the route turns off and
// the DXIL port keeps the programs.
constexpr int kNvFault = 0x7FFFFFFF;
std::atomic<unsigned long> gFaultCode{};
int Faulted(unsigned long code) noexcept
{
    gFaultCode.store(code, std::memory_order_relaxed);
    return EXCEPTION_EXECUTE_HANDLER;
}
int GuardedCreate(NvCreate create, ID3D12Device* device, const void* data, uint32_t size, const char* name, void** handle,
                  uint32_t threads = 128) noexcept
{
    __try { return create(device, data, size, threads, 1, 1, name, handle); }
    __except (Faulted(GetExceptionCode())) { return kNvFault; }
}
int GuardedLaunch(NvLaunch launch, ID3D12GraphicsCommandList* list, void* kernel, uint32_t x, uint32_t y, uint32_t z,
                  const void* params, uint32_t size) noexcept
{
    __try { return launch(list, kernel, x, y, z, params, size); }
    __except (Faulted(GetExceptionCode())) { return kNvFault; }
}
int GuardedObject(NvDescriptorObject object, DescriptorObject* request) noexcept
{
    __try { return object(request); }
    __except (Faulted(GetExceptionCode())) { return kNvFault; }
}

bool LoadNvapi(Nvapi& api, std::string& reason)
{
    using namespace adapter_discovery;
    std::array<wchar_t, kPathCapacity> systemDirectory{}, stubPath{}, loadedPath{};
    const UINT systemLength = GetSystemDirectoryW(systemDirectory.data(), static_cast<UINT>(systemDirectory.size()));
    if (!systemLength || systemLength >= systemDirectory.size()
        || swprintf_s(stubPath.data(), stubPath.size(), L"%ls\\nvapi64.dll", systemDirectory.data()) < 0)
    { reason = "nvapi_path"; return false; }
    // Kept for the process lifetime (the route holds its functions).
    const HMODULE dispatcher = LoadLibraryExW(stubPath.data(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dispatcher) { reason = "nvapi_missing"; return false; }
    HMODULE pinned{};
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCWSTR>(dispatcher), &pinned);
    const DWORD stubLength = GetModuleFileNameW(dispatcher, loadedPath.data(), static_cast<DWORD>(loadedPath.size()));
    if (!stubLength || stubLength >= loadedPath.size()
        || (!NvapiOwnerPath(systemDirectory.data(), loadedPath.data(), true) && !adapter_discovery::SameFile(loadedPath.data(), stubPath.data())))
    { reason = "nvapi_not_system"; return false; }
    const auto query = reinterpret_cast<NvQuery>(GetProcAddress(dispatcher, "nvapi_QueryInterface"));
    if (!OwnedCode(dispatcher, reinterpret_cast<void*>(query))) { reason = "nvapi_query_owner"; return false; }
    const std::array<uint32_t, 5> ids{kIdInitialize, kIdCreate, kIdLaunch, kIdDestroy, kIdDescriptorObject};
    std::array<void*, 5> targets{};
    for (size_t i = 0; i < ids.size(); ++i)
    {
        targets[i] = query(ids[i]);
        ModuleReference owner;
        if (!targets[i] || !owner.Acquire(targets[i])) { reason = "nvapi_function_missing"; return false; }
        const DWORD ownerLength = GetModuleFileNameW(owner.module, loadedPath.data(), static_cast<DWORD>(loadedPath.size()));
        // A detour (OptiScaler hooks nvapi_QueryInterface for some ids) is never driver-owned code.
        if (!ownerLength || ownerLength >= loadedPath.size() || !NvapiOwnerPath(systemDirectory.data(), loadedPath.data())
            || !OwnerFactoryMatches(owner.module, ids[i], targets[i]) || query(ids[i]) != targets[i])
        { reason = "nvapi_function_owner"; return false; }
        // Keep the owner mapped for the process lifetime as well.
        HMODULE keep{};
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCWSTR>(targets[i]), &keep);
    }
    api = {reinterpret_cast<NvInitialize>(targets[0]), reinterpret_cast<NvCreate>(targets[1]),
        reinterpret_cast<NvLaunch>(targets[2]), reinterpret_cast<NvDestroy>(targets[3]),
        reinterpret_cast<NvDescriptorObject>(targets[4])};
    if (api.initialize() != 0) { reason = "nvapi_initialize"; return false; }
    return true;
}

// Compute capability and name of the adapter with this LUID, through the CUDA driver API (nvcuda.dll); no context.
// The name is the driver's (OptiScaler's GPU spoofing changes DXGI/NVAPI, not nvcuda).
bool Capability(const LUID& luid, int& major, int& minor, std::string& name)
{
    using CuInit = int (WINAPI*)(unsigned int);
    using CuDeviceGetCount = int (WINAPI*)(int*);
    using CuDeviceGet = int (WINAPI*)(int*, int);
    using CuDeviceComputeCapability = int (WINAPI*)(int*, int*, int);
    using CuDeviceGetLuid = int (WINAPI*)(char*, unsigned int*, int);
    using CuDeviceGetName = int (WINAPI*)(char*, int, int);
    HMODULE cuda = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!cuda) return false;
    auto* initialize = reinterpret_cast<CuInit>(GetProcAddress(cuda, "cuInit"));
    auto* getCount = reinterpret_cast<CuDeviceGetCount>(GetProcAddress(cuda, "cuDeviceGetCount"));
    auto* getDevice = reinterpret_cast<CuDeviceGet>(GetProcAddress(cuda, "cuDeviceGet"));
    auto* getCapability = reinterpret_cast<CuDeviceComputeCapability>(GetProcAddress(cuda, "cuDeviceComputeCapability"));
    auto* getLuid = reinterpret_cast<CuDeviceGetLuid>(GetProcAddress(cuda, "cuDeviceGetLuid"));
    auto* getName = reinterpret_cast<CuDeviceGetName>(GetProcAddress(cuda, "cuDeviceGetName"));
    int count = 0;
    bool complete = initialize && getCount && getDevice && getCapability && getLuid && getName
        && initialize(0) == 0 && getCount(&count) == 0 && count > 0;
    uint32_t matches = 0;
    for (int ordinal = 0; complete && ordinal < count; ++ordinal)
    {
        int device = 0, candidateMajor = 0, candidateMinor = 0;
        std::array<char, sizeof(LUID)> raw{};
        std::array<char, 256> candidateName{};
        unsigned int nodeMask = 0;
        if (getDevice(&device, ordinal) != 0 || getCapability(&candidateMajor, &candidateMinor, device) != 0
            || getLuid(raw.data(), &nodeMask, device) != 0
            || getName(candidateName.data(), int(candidateName.size() - 1), device) != 0) { complete = false; break; }
        LUID candidate{};
        std::memcpy(&candidate, raw.data(), sizeof(candidate));
        if (candidate.LowPart == luid.LowPart && candidate.HighPart == luid.HighPart)
        {
            ++matches;
            major = candidateMajor;
            minor = candidateMinor;
            name = candidateName.data();
        }
    }
    FreeLibrary(cuda);
    return complete && matches == 1;
}

UINT VendorOf(const LUID& luid)
{
    return adapter_identity::Probe(luid).vendorId;
}

// ---- state -------------------------------------------------------------------------------------------
std::mutex gMutex;
// The D3D12 route's frame generator and the Vulkan route (cuda_vulkan.cpp, VulkanTensor.cpp) both set it
std::atomic<LogFunction> gLog{};
std::atomic<State> gState{State::NotAttempted};
std::string gReason;
int gMajor{}, gMinor{};
Nvapi gNvapi{};
std::array<void*, std::size(kKernels)> gKernels{};
std::atomic<bool> gActive{};
std::atomic<uint32_t> gCudaLayerOffMask{0u};
std::atomic<bool> gLatchArmed{false};
xefg_cuda_policy::CrashLatchKey gLatchKey{};   // set by Install before the first launch
std::atomic<bool> gLayeredLogged{false};
std::mutex gWrappedOwnerMutex;
std::string gWrappedOwner;

void RecordWrappedOwner(std::string_view owner) noexcept
{
    if (owner.empty()) return;
    try
    {
        std::lock_guard lock(gWrappedOwnerMutex);
        gWrappedOwner.assign(owner.begin(), owner.end());
    }
    catch (...) {}
}

void RecordWrappedOwnerIfEmpty(std::string_view owner) noexcept
{
    if (owner.empty()) return;
    try
    {
        std::lock_guard lock(gWrappedOwnerMutex);
        if (gWrappedOwner.empty())
            gWrappedOwner.assign(owner.begin(), owner.end());
    }
    catch (...) {}
}
std::mutex gUnknownFlowMutex;
std::vector<std::string> gUnknownFlowHashes;
IUnknown* gDeviceIdentity{};     // held reference; the route's kernels belong to this device

constexpr GUID kFlowRootSigGuid =
    { 0x9c4b7f12, 0x3e6a, 0x4b8d, { 0xa1, 0x2e, 0x5f, 0x7c, 0x89, 0x0d, 0x41, 0x63 } };

void PinCudaRouteModule() noexcept
{
    static const bool pinned = []() noexcept {
        HMODULE mod = nullptr;
        return GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCWSTR>(&PinCudaRouteModule), &mod) != 0;
    }();
    (void)pinned;
}

std::filesystem::path CrashLatchPath() noexcept
{
    try
    {
        wchar_t localAppData[MAX_PATH]{};
        const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
        if (len == 0 || len >= MAX_PATH)
            return {};
        std::filesystem::path dir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        return dir / L"cuda_crash_latch.txt";
    }
    catch (...)
    {
        return {};
    }
}

std::string QueryAdapterDriverVersion(const LUID& luid) noexcept
{
    try
    {
        ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory)
            return "unknown";
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) || !adapter)
            return "unknown";
        LARGE_INTEGER umd{};
        if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
            return "unknown";
        return xefg_cuda_policy::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
    }
    catch (...)
    {
        return "unknown";
    }
}

// Who compiles this process's pipelines, for the ones that are kept: the driver, and which Direct3D it is, the one of Windows or one that came with the game
uint64_t PipelinesMadeBy(uint32_t vendorId, const LUID& luid) noexcept
{
    uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](uint64_t value) { hash = (hash ^ value) * 0x100000001b3ull; };
    for (const char c : QueryAdapterDriverVersion(luid))
        mix(static_cast<unsigned char>(c));
    for (const wchar_t* name : { L"D3D12Core.dll", L"d3d12.dll", vendorId == 0x1414u ? L"d3d10warp.dll" : nullptr })
    {
        const auto* const base = name ? reinterpret_cast<const uint8_t*>(GetModuleHandleW(name)) : nullptr;
        const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (!base || dos->e_magic != IMAGE_DOS_SIGNATURE)
        {
            mix(0u);
            continue;
        }
        const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        mix(uint64_t{ nt->FileHeader.TimeDateStamp } << 32u | nt->OptionalHeader.CheckSum);
        mix(nt->OptionalHeader.SizeOfImage);
    }
    return hash;
}

void WriteCrashLatchFile(const xefg_cuda_policy::CrashLatchRecord& rec) noexcept
{
    try
    {
        const auto path = CrashLatchPath();
        if (path.empty())
            return;
        std::ofstream out(path, std::ios::trunc);
        if (out.is_open())
        {
            const std::string body = xefg_cuda_policy::FormatCrashLatchRecord(rec);
            out.write(body.data(), static_cast<std::streamsize>(body.size()));
            out.flush();
        }
    }
    catch (...) {}
}

void ClearCrashLatchFile() noexcept
{
    if (!gLatchArmed.exchange(false, std::memory_order_acq_rel))
        return;
    try
    {
        const auto path = CrashLatchPath();
        if (!path.empty())
            DeleteFileW(path.c_str());
    }
    catch (...) {}
}

// The latch is armed twice: around kernel creation (Install) and from the first CUDA launch until
// kStableLaunchesThreshold launches. Between the two, and whenever the route ends up unavailable, it is clear, so a
// session that never launches a kernel (FG off, another network path, quit at the menu) cannot latch CUDA off.
std::atomic<uint64_t> gLatchClearAt{xefg_cuda_policy::kStableLaunchesThreshold};
void NoteLaunchForCrashLatch(uint64_t launchCount) noexcept
{
    if (launchCount == 1u)
    {
        if (!gLatchKey.Valid() || gLatchArmed.exchange(true, std::memory_order_acq_rel))
            return;
        WriteCrashLatchFile({ true, gLatchKey });
    }
    else if (launchCount == gLatchClearAt.load(std::memory_order_acquire))
    {
        ClearCrashLatchFile();
    }
}

// Kernels no launch of this session has run yet, the U-Net chain's from the menu: the same watch once more
void RearmCrashLatch(uint64_t launchCount) noexcept
{
    if (!gLatchKey.Valid())
        return;
    gLatchClearAt.store(launchCount + xefg_cuda_policy::kStableLaunchesThreshold, std::memory_order_release);
    WriteCrashLatchFile({ true, gLatchKey });
}

// Bounds-checked DXBC RTS0 parser: returns true if root signature matches XeFG Flow layers:
// 3 root params: [0] DescriptorTable (t0 + u0, 2 descriptors, no t4), [1] DescriptorTable (3 SRVs), [2] 12 32-bit constants.
bool IsFlowLayerRootSignatureBlob(const void* blob, SIZE_T bytes) noexcept
{
    if (!blob || bytes < 36 || bytes > (1u << 20))
        return false;
    const auto* base = static_cast<const uint8_t*>(blob);
    auto readU32 = [&](size_t off, uint32_t& out) -> bool {
        if (off + 4 > bytes) return false;
        std::memcpy(&out, base + off, 4);
        return true;
    };
    uint32_t magic = 0, partCount = 0;
    if (!readU32(0, magic) || magic != 0x43425844u) // 'DXBC'
        return false;
    if (!readU32(28, partCount) || partCount == 0 || partCount > 64)
        return false;
    for (uint32_t p = 0; p < partCount; ++p)
    {
        uint32_t partOff = 0;
        if (!readU32(32 + size_t(p) * 4, partOff))
            return false;
        uint32_t fourcc = 0, partSize = 0;
        if (!readU32(partOff, fourcc) || !readU32(partOff + 4, partSize))
            return false;
        if (fourcc != 0x30535452u) // 'RTS0'
            continue;
        const size_t rsBase = size_t(partOff) + 8;
        if (rsBase + 24 > bytes || partSize < 24 || rsBase + partSize > bytes)
            return false;
        uint32_t version = 0, numParams = 0, paramsOff = 0;
        if (!readU32(rsBase + 0, version) || !readU32(rsBase + 4, numParams) || !readU32(rsBase + 8, paramsOff))
            return false;
        if ((version != 1u && version != 2u) || numParams != 3u)
            return false;
        const size_t pTable = rsBase + paramsOff;
        if (pTable + 3 * 12 > rsBase + partSize)
            return false;
        uint32_t t0 = 0, v0 = 0, o0 = 0;
        uint32_t t1 = 0, v1 = 0, o1 = 0;
        uint32_t t2 = 0, v2 = 0, o2 = 0;
        if (!readU32(pTable + 0, t0) || !readU32(pTable + 4, v0) || !readU32(pTable + 8, o0)) return false;
        if (!readU32(pTable + 12, t1) || !readU32(pTable + 16, v1) || !readU32(pTable + 20, o1)) return false;
        if (!readU32(pTable + 24, t2) || !readU32(pTable + 28, v2) || !readU32(pTable + 32, o2)) return false;
        (void)v0; (void)v1; (void)v2;
        if (t0 != 0u || t1 != 0u || t2 != 1u) // DescriptorTable, DescriptorTable, 32BitConstants
            return false;
        // Param 2: ShaderRegister(0), RegisterSpace(0), Num32BitValues(12)
        uint32_t numConsts = 0;
        if (!readU32(rsBase + o2 + 8, numConsts) || numConsts != 12u)
            return false;
        // Param 0: DescriptorTable -> count SRV + UAV descriptors (Flow has 1 SRV t0 + 1 UAV u0 = 2 total, no t4)
        const size_t rangeStride = (version == 2u) ? 24u : 20u;
        uint32_t nr0 = 0, ro0 = 0;
        if (!readU32(rsBase + o0, nr0) || !readU32(rsBase + o0 + 4, ro0) || nr0 == 0 || nr0 > 8)
            return false;
        uint32_t p0Srv = 0, p0Uav = 0;
        for (uint32_t r = 0; r < nr0; ++r)
        {
            const size_t rAt = rsBase + ro0 + size_t(r) * rangeStride;
            uint32_t rType = 0, rNum = 0;
            if (!readU32(rAt, rType) || !readU32(rAt + 4, rNum)) return false;
            if (rType == 0u) p0Srv += rNum;      // SRV
            else if (rType == 1u) p0Uav += rNum; // UAV
            else return false;
        }
        if (p0Srv != 1u || p0Uav != 1u)
            return false;
        // Param 1: DescriptorTable -> 3 SRVs (t1, t2, t3)
        uint32_t nr1 = 0, ro1 = 0;
        if (!readU32(rsBase + o1, nr1) || !readU32(rsBase + o1 + 4, ro1) || nr1 == 0 || nr1 > 8)
            return false;
        uint32_t p1Srv = 0;
        for (uint32_t r = 0; r < nr1; ++r)
        {
            const size_t rAt = rsBase + ro1 + size_t(r) * rangeStride;
            uint32_t rType = 0, rNum = 0;
            if (!readU32(rAt, rType) || !readU32(rAt + 4, rNum)) return false;
            if (rType == 0u) p1Srv += rNum;
            else return false;
        }
        return p1Srv == 3u;
    }
    return false;
}
ID3D12Device* gDevice{};
uintptr_t gProviderBegin{}, gProviderEnd{};
uintptr_t gWrapperBegin{}, gWrapperEnd{};   // the image of the wrapper the provider's device came through, if any
uintptr_t gRuntimeBegin{}, gRuntimeEnd{};   // dredtable.1: the image of the runtime's device table (its D3D12Core.dll)
UINT gIncrement{};
std::atomic<uint64_t> gLaunches{}, gFallbacks{}, gLayerBinds{};
std::atomic<bool> gExecuteListLogged{};
std::atomic<uint32_t> gLayerCount{};
std::array<std::atomic<bool>, std::size(kLayers)> gLayerSeen{};

void Log(const char* stage, const std::string& fields) noexcept
{
    if (const auto log = gLog.load(std::memory_order_relaxed)) log(stage, fields);
}

// Recognized pipeline states: open addressing on the pointer (inserted under gMutex, read lock-free).
constexpr size_t kSlots = 512;
std::array<std::atomic<void*>, kSlots> gKeys{};
std::array<std::atomic<uint8_t>, kSlots> gValues{};
std::vector<ID3D12PipelineState*> gHeld;
std::atomic<bool> gAnyLayer{};
// cudaheld.1: sequence lock so Lookup() can run lock-free while ContextRetired()/Prune() rebuilds gKeys/gValues.
std::atomic<uint64_t> gPipelineGeneration{};
std::atomic<uint64_t> gCacheEpoch{ 1 };
PipelineBlobCache gBlobCache;

size_t Home(const void* key) noexcept
{
    return size_t(((reinterpret_cast<uintptr_t>(key) >> 4) * 0x9E3779B97F4A7C15ull) >> 55) & (kSlots - 1);
}
uint8_t Lookup(const void* key) noexcept
{
    if (!key || !gAnyLayer.load(std::memory_order_acquire)) return 0;
    for (int attempt = 0; attempt < 64; ++attempt)
    {
        const uint64_t gen1 = gPipelineGeneration.load(std::memory_order_acquire);
        if (gen1 & 1ull)
        {
            _mm_pause();
            continue;
        }
        uint8_t result = 0;
        for (size_t n = 0, i = Home(key); n < kSlots; ++n, i = (i + 1) & (kSlots - 1))
        {
            const void* found = gKeys[i].load(std::memory_order_acquire);
            if (found == key) { result = gValues[i].load(std::memory_order_relaxed); break; }
            if (!found) break;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (gPipelineGeneration.load(std::memory_order_relaxed) == gen1)
            return result;
    }
    return 0;
}
bool Insert(void* key, uint8_t value) noexcept // under gMutex
{
    if (gHeld.size() >= kSlots/2) return false;
    for (size_t n = 0, i = Home(key); n < kSlots; ++n, i = (i + 1) & (kSlots - 1))
    {
        void* found = gKeys[i].load(std::memory_order_relaxed);
        if (found == key) { gValues[i].store(value, std::memory_order_relaxed); return true; }
        if (!found)
        {
            gValues[i].store(value, std::memory_order_relaxed);
            gKeys[i].store(key, std::memory_order_release);
            return true;
        }
    }
    return false;
}
// A provider context that is gone releases its pipeline states; the route's references then keep them alive for no
// reason. At the held limit, drop those and rebuild the key table from the rest (a pipeline state another context
// still uses stays recognized).
void Prune() noexcept // gMutex held
{
    std::vector<ID3D12PipelineState*> survivors;
    survivors.reserve(gHeld.size());
    for (ID3D12PipelineState* state : gHeld)
    {
        state->AddRef();
        if (state->Release() > 1) survivors.push_back(state);
        else state->Release();
    }
    if (survivors.size() == gHeld.size()) return;
    std::vector<std::pair<void*, uint8_t>> entries;
    entries.reserve(survivors.size());
    for (ID3D12PipelineState* state : survivors) entries.emplace_back(state, Lookup(state));
    gPipelineGeneration.fetch_add(1ull, std::memory_order_acq_rel); // odd: table rebuild in progress
    for (auto& key : gKeys) key.store(nullptr, std::memory_order_relaxed);
    for (auto& value : gValues) value.store(0, std::memory_order_relaxed);
    gHeld.swap(survivors);
    for (const auto& [key, value] : entries) Insert(key, value);
    gLayerCount.store(uint32_t(std::count_if(entries.begin(), entries.end(), [](const auto& e) { return e.second <= std::size(kLayers); })),
        std::memory_order_relaxed);
    gAnyLayer.store(!gHeld.empty(), std::memory_order_release);
    gPipelineGeneration.fetch_add(1ull, std::memory_order_release); // even: stable
    gCacheEpoch.fetch_add(1, std::memory_order_release);
}


// ---- vtable patches ----------------------------------------------------------------------------------
// Slots of the D3D12 ABI (d3d12.h). Device: CreateComputePipelineState, CreateCommandList,
// ID3D12Device2::CreatePipelineState and ID3D12Device4::CreateCommandList1. Command list: the methods that carry
// compute recording state.
constexpr int kCreateComputePipelineState = 11, kCreateCommandList = 12, kCreateRootSignature = 16, kSetResidencyPriority = 46, kCreatePipelineState = 47, kCreateCommandList1 = 51;
constexpr int kCreateDescriptorHeap = 14, kCreateShaderResourceView = 18, kCreateUnorderedAccessView = 19, kCopyDescriptors = 23, kCopyDescriptorsSimple = 24, kCreatePlacedResource = 29;
constexpr int kReset = 10, kDispatch = 14, kSetPipelineState = 25, kSetDescriptorHeaps = 28,
    kSetComputeRootSignature = 29, kSetComputeRootDescriptorTable = 31, kSetComputeRoot32BitConstant = 33,
    kSetComputeRoot32BitConstants = 35;
constexpr int kVtableSlots = 64;
constexpr std::array<int, 8> kListSlots{kReset, kDispatch, kSetPipelineState, kSetDescriptorHeaps, kSetComputeRootSignature,
    kSetComputeRootDescriptorTable, kSetComputeRoot32BitConstant, kSetComputeRoot32BitConstants};
using Hook = std::pair<int, void*>;

// Puts hook into slot, recording the pointer it replaces in original first (a hook running on another
// thread finds it). Another module patching the slot concurrently: its value becomes the original. A slot
// that already holds hook keeps the original the caller recorded. protect: the slot is not writable as it
// is (image data) and is made writable for the exchange only.
bool HookSlot(void** slot, void*& original, void* hook, bool protect) noexcept
{
    void* expected = *slot;
    while (expected != hook)
    {
        original = expected;
        DWORD old{}, unused{};
        if (protect && !VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old)) return false;
        void* prior = InterlockedCompareExchangePointer(slot, hook, expected);
        if (protect) VirtualProtect(slot, sizeof(void*), old, &unused);
        if (prior == expected) return true;
        expected = prior;
    }
    return true;
}

struct Patch { void** vtable{}; std::array<void*, kVtableSlots> original{}; };
constexpr size_t kMaxPatches = 8;
std::array<Patch, kMaxPatches> gDevicePatches{};
std::atomic<uint32_t> gDevicePatchCount{};

template <class F>
F DeviceOriginal(void* self, int slot) noexcept
{
    void** vtable = *static_cast<void***>(self);
    const uint32_t n = gDevicePatchCount.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i) if (gDevicePatches[i].vtable == vtable) return reinterpret_cast<F>(gDevicePatches[i].original[slot]);
    // A copy of a patched vtable (another module's per-object swap) carries our pointer: chain to an original.
    for (uint32_t i = 0; i < n; ++i) if (gDevicePatches[i].original[slot]) return reinterpret_cast<F>(gDevicePatches[i].original[slot]);
    return nullptr;
}

const void* DeviceMethod(ID3D12Device* device, int slot) noexcept
{
    void** const vtable = *reinterpret_cast<void***>(device);
    const uint32_t n = gDevicePatchCount.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i)
        if (gDevicePatches[i].vtable == vtable && gDevicePatches[i].original[slot]) return gDevicePatches[i].original[slot];
    return vtable[slot];
}

// Publishes the originals before the exchange, so a hook running on another thread finds them.
bool ApplyDevice(void** vtable, std::span<const Hook> hooks) noexcept
{
    PinCudaRouteModule();
    const uint32_t n = gDevicePatchCount.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i) if (gDevicePatches[i].vtable == vtable) return true;
    if (n >= kMaxPatches) return false;
    Patch& patch = gDevicePatches[n];
    patch.vtable = vtable;
    for (const auto& [slot, hook] : hooks)
    {
        if (vtable[slot] == hook) return false; // a vtable copy that already carries our hooks
        patch.original[slot] = vtable[slot];
    }
    gDevicePatchCount.store(n + 1, std::memory_order_release);
    for (const auto& [slot, hook] : hooks)
        if (!HookSlot(&vtable[slot], patch.original[slot], hook, true)) return false;
    return true;
}

// W1d-B: appends extra device vtable hooks (descriptor/placed tracking) to an already-patched
// or newly tracked vtable without disturbing existing slots.
bool ApplyDeviceExtraSlots(void** vtable, std::span<const Hook> hooks) noexcept
{
    PinCudaRouteModule();
    const uint32_t n = gDevicePatchCount.load(std::memory_order_acquire);
    Patch* target = nullptr;
    for (uint32_t i = 0; i < n; ++i)
    {
        if (gDevicePatches[i].vtable == vtable) { target = &gDevicePatches[i]; break; }
    }
    if (!target)
    {
        if (n >= kMaxPatches) return false;
        target = &gDevicePatches[n];
        target->vtable = vtable;
        for (const auto& [slot, hook] : hooks)
        {
            if (vtable[slot] == hook) return true;
            target->original[slot] = vtable[slot];
        }
        gDevicePatchCount.store(n + 1, std::memory_order_release);
    }
    else
    {
        for (const auto& [slot, hook] : hooks)
        {
            if (vtable[slot] == hook || target->original[slot] != nullptr)
                continue;
            target->original[slot] = vtable[slot];
        }
    }
    for (const auto& [slot, hook] : hooks)
    {
        if (vtable[slot] == hook) continue;
        if (!HookSlot(&vtable[slot], target->original[slot], hook, true)) return false;
    }
    return true;
}

using CreateDescriptorHeapFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**);
using CreateSrvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CopyDescriptorsFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, D3D12_DESCRIPTOR_HEAP_TYPE);
using CopyDescriptorsSimpleFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE);
using CreatePlacedResourceFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**);

// XeFG's shader visible heap gets some places more, for this mod's own views: a list only reads from one heap
HRESULT STDMETHODCALLTYPE HookCreateDescriptorHeap(ID3D12Device* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out)
{
    const auto orig = DeviceOriginal<CreateDescriptorHeapFn>(self, kCreateDescriptorHeap);
    if (!orig) return E_FAIL;
    if (desc && out && desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && (desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) &&
        xefg_provider_desc::IsInProviderCall())
    {
        D3D12_DESCRIPTOR_HEAP_DESC larger = *desc;
        larger.NumDescriptors += xefg_provider_desc::kOwnDescriptors;
        if (SUCCEEDED(orig(self, &larger, riid, out)) && *out)
        {
            xefg_provider_desc::OnLargerDescriptorHeap(static_cast<IUnknown*>(*out), desc->NumDescriptors);
            return S_OK;
        }
    }
    return orig(self, desc, riid, out);
}

void STDMETHODCALLTYPE HookCreateShaderResourceView(ID3D12Device* self, ID3D12Resource* resource,
    const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    const auto orig = DeviceOriginal<CreateSrvFn>(self, kCreateShaderResourceView);
    if (orig) orig(self, resource, desc, dest);
    if (!xefg_provider_desc::IsInProviderCall()) return;
    xefg_provider_desc::OnCreateShaderResourceView(self, resource, desc, dest);
}

void STDMETHODCALLTYPE HookCreateUnorderedAccessView(ID3D12Device* self, ID3D12Resource* resource,
    ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    const auto orig = DeviceOriginal<CreateUavFn>(self, kCreateUnorderedAccessView);
    if (orig) orig(self, resource, counter, desc, dest);
    if (!xefg_provider_desc::IsInProviderCall()) return;
    xefg_provider_desc::OnCreateUnorderedAccessView(self, resource, counter, desc, dest);
}

void STDMETHODCALLTYPE HookCopyDescriptors(ID3D12Device* self, UINT numDestRanges,
    const D3D12_CPU_DESCRIPTOR_HANDLE* destStarts, const UINT* destSizes,
    UINT numSrcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes,
    D3D12_DESCRIPTOR_HEAP_TYPE heapType)
{
    const auto orig = DeviceOriginal<CopyDescriptorsFn>(self, kCopyDescriptors);
    if (orig) orig(self, numDestRanges, destStarts, destSizes, numSrcRanges, srcStarts, srcSizes, heapType);
    if (!xefg_provider_desc::IsInProviderCall()) return;
    xefg_provider_desc::OnCopyDescriptors(self, numDestRanges, destStarts, destSizes, numSrcRanges, srcStarts, srcSizes, heapType);
}

void STDMETHODCALLTYPE HookCopyDescriptorsSimple(ID3D12Device* self, UINT numDescriptors,
    D3D12_CPU_DESCRIPTOR_HANDLE destStart, D3D12_CPU_DESCRIPTOR_HANDLE srcStart,
    D3D12_DESCRIPTOR_HEAP_TYPE heapType)
{
    const auto orig = DeviceOriginal<CopyDescriptorsSimpleFn>(self, kCopyDescriptorsSimple);
    if (orig) orig(self, numDescriptors, destStart, srcStart, heapType);
    if (!xefg_provider_desc::IsInProviderCall()) return;
    xefg_provider_desc::OnCopyDescriptorsSimple(self, numDescriptors, destStart, srcStart, heapType);
}

HRESULT STDMETHODCALLTYPE HookCreatePlacedResource(ID3D12Device* self, ID3D12Heap* heap, UINT64 heapOffset,
    const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES initialState, const D3D12_CLEAR_VALUE* clearValue,
    REFIID riid, void** outRes)
{
    const auto orig = DeviceOriginal<CreatePlacedResourceFn>(self, kCreatePlacedResource);
    const HRESULT hr = orig ? orig(self, heap, heapOffset, desc, initialState, clearValue, riid, outRes) : E_FAIL;
    if (SUCCEEDED(hr) && outRes && *outRes && xefg_provider_desc::IsInProviderCall())
    {
        ID3D12Resource* res = nullptr;
        if (riid == __uuidof(ID3D12Resource))
            res = static_cast<ID3D12Resource*>(*outRes);
        else if (SUCCEEDED(static_cast<IUnknown*>(*outRes)->QueryInterface(__uuidof(ID3D12Resource), reinterpret_cast<void**>(&res))) && res)
            res->Release();
        if (res)
            xefg_provider_desc::OnCreatePlacedResource(self, heap, heapOffset, desc, res);
    }
    return hr;
}

// ---- the provider's command lists ----------------------------------------------------------------------
// A list is hooked through the table it keeps after its first Reset. The system runtime's lists keep the
// table of their class (in its image). An Agility SDK runtime (a D3D12Core.dll the game ships, e.g.
// Witcher 3's SDK 619) moves each list from its image table into the list's own table, embedded in the
// list object, at creation or at the latest on the first Reset: a copy of the image table whose fast-path
// slots then call the driver directly, so a hook in the image table never sees those calls
// (tests/xess_cuda --expect-agility). The provider's lists therefore get their first Reset where they are
// created (HookCreateCommandList*), and the hooks go into the table each one then keeps. An Agility image
// table is never written: hooks copied from it into the game's own list tables would also be refused by
// modules that validate those tables (Witcher DOTS, which then falls back to raster hair). A wrapper's image
// table is not an Agility one: it is the table its lists keep and forward through (OptiScaler's dxgi.dll proxy
// in Cyberpunk), so AdoptList adopts it as shared. dredtable.1: an Agility
// runtime that intercepts every call (DRED) keeps each list on its class table after the first Reset; that table is
// shared, as the system runtime's is (AdoptList).
struct ListTable
{
    std::atomic<void**> table{};               // key; a retired own table keeps its originals
    bool gone{};                               // its list is destroyed: another table may have this cell (ListTables.h)
    std::array<void*, kVtableSlots> original{};
    std::atomic<bool> complete{};              // every hook installed: its Dispatch may launch
    bool shared{};
    bool runtimeClass{};                       // dredtable.1: shared, the class table of the device's Agility runtime
    ID3D12GraphicsCommandList* list{};         // an own table's list, held until the table is retired
    ID3D12CommandAllocator* allocator{};       // the temporary allocator of a CreateCommandList1 list's first Reset
};
xefg_cuda::ListTables<ListTable, 256> gTables;  // written under gMutex
// A hooked shared table's originals by list type (direct, compute). A list that moves from that table to
// a copy of it carries our pointers there and forwards through these.
std::array<std::array<std::atomic<void*>, kVtableSlots>, 2> gSharedOriginal{};
size_t TypeIndex(D3D12_COMMAND_LIST_TYPE type) noexcept { return type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? 1 : 0; }

ListTable* FindTable(void** table) noexcept { return gTables.Find(table); }

const std::array<void*, kVtableSlots>& ListHooks() noexcept;

// A table the route wrote: every slot it patches carries its hook. A per-list copy of a hooked shared table does
// too, though it is not one of gTables (the runtime may copy the table after adoption).
bool HookedTable(void** table) noexcept
{
    if (!table) return false;
    const auto& hooks = ListHooks();
    for (int slot : kListSlots)
        if (table[slot] != hooks[slot]) return false;
    return true;
}

// ---- the recording state of the current list, per thread ---------------------------------------------
// The replaced Dispatch needs the pipeline state, the CBV/SRV/UAV heap, root tables 0 and 1 and the
// root constants. Kept for one list (and its table) per thread: another list on the same thread starts
// over, and an incomplete state keeps the Dispatch.
// Also caches the resolved ListTable*, heap start handles, and per-recording NVAPI independent descriptor
// handles (modeled on f5low-fg-main's xefg_pack_d3d.h handle caching) to avoid repeated hash-table, COM,
// and NVAPI driver calls on the render thread hot path.
struct DescCacheEntry
{
    uint64_t key{};   // ((index + 1) << 1) | (type & 1), 0 = empty
    uint64_t handle{};
};
constexpr size_t kDescCacheSlots = 64;

struct LayerReplayEntry
{
    ID3D12DescriptorHeap* heap{};
    UINT64 table0{};
    UINT64 table1{};
    UINT x{};
    UINT y{};
    uint32_t gridX{};
    uint32_t gridY{};
    XefgCudaParams params{};
};


// Persists across HookReset on the same thread as long as the shader-visible CBV/SRV/UAV heap and context
// epoch are unchanged, mirroring CUDA Graph parameter-update replay (avoiding ~100 NvAPI descriptor lookups per frame).
struct PersistentHeapCache
{
    ID3D12DescriptorHeap* rawHeap{};
    ID3D12DescriptorHeap* heap{};
    uint64_t epoch{};
    UINT64 heapGpuStart{};
    SIZE_T heapCpuStart{};
    UINT heapNumDescriptors{};
    std::array<DescCacheEntry, kDescCacheSlots> descCache{};
    std::array<LayerReplayEntry, std::size(kLayers)> layerCache{};

    void BindHeap(ID3D12DescriptorHeap* nextRawHeap, ID3D12DescriptorHeap* nextHeap, UINT64 gpuStart, SIZE_T cpuStart, UINT numDescriptors) noexcept
    {
        const uint64_t curEpoch = gCacheEpoch.load(std::memory_order_acquire);
        if (heap != nextHeap || epoch != curEpoch ||
            heapGpuStart != gpuStart || heapCpuStart != cpuStart || heapNumDescriptors != numDescriptors)
        {
            rawHeap = nextRawHeap;
            heap = nextHeap;
            epoch = curEpoch;
            heapGpuStart = gpuStart;
            heapCpuStart = cpuStart;
            heapNumDescriptors = numDescriptors;
            descCache = {};
            layerCache = {};
        }
        else if (rawHeap != nextRawHeap)
        {
            rawHeap = nextRawHeap;
        }
    }
};

struct Recording
{
    void* list{};
    void** table{};
    const ListTable* tableRecord{};
    bool tableHooked{};
    ID3D12PipelineState* lastState{};
    uint8_t layer{};
    uint8_t first{};                   // a flow net's first layer (kFirstLayers), from 1
    const char* passName{};
    ID3D12DescriptorHeap* heap{};
    D3D12_GPU_DESCRIPTOR_HANDLE heapGpuStart{};
    D3D12_CPU_DESCRIPTOR_HANDLE heapCpuStart{};
    UINT heapNumDescriptors{};
    D3D12_GPU_DESCRIPTOR_HANDLE tables[2]{};
    uint32_t tableMask{};
    uint32_t constants[12]{};
    uint32_t constantMask{};
};
// The table of pipelines counts kLayers from 1 and the flow nets' first layers after them
void Bind(Recording& r, ID3D12PipelineState* state) noexcept
{
    const uint8_t found = Lookup(state);
    r.layer = found <= std::size(kLayers) ? found : uint8_t{};
    r.first = found <= std::size(kLayers) ? uint8_t{} : uint8_t(found - std::size(kLayers));
}
thread_local Recording tRecording;
thread_local PersistentHeapCache tHeapCache;

// The list of this thread's Execute and the table it has. The passes of OpticalD3d12.cpp put one of their own over that, which forwards
// to this route's hooks (ExecuteGuard.h): everything here goes by the one below.
thread_local void* tEvalList = nullptr;
thread_local void** tEvalTable = nullptr;
void** TableOf(void* list) noexcept { return list == tEvalList ? tEvalTable : *static_cast<void***>(list); }

// NVAPI gets the list as it is without that other table
struct ScopedOwnTable
{
    void*** at;
    void** over;
    explicit ScopedOwnTable(void* list) noexcept : at(static_cast<void***>(list)), over(*at)
    {
        if (void** own = TableOf(list); own != over) *at = own;
    }
    ~ScopedOwnTable() { if (*at != over) *at = over; }
    ScopedOwnTable(const ScopedOwnTable&) = delete;
    ScopedOwnTable& operator=(const ScopedOwnTable&) = delete;
};

void InitRecording(Recording& r, void* list) noexcept
{
    void** table = TableOf(list);
    const ListTable* rec = FindTable(table);
    r = Recording{list, table, rec, rec ? false : HookedTable(table)};
}

Recording& Track(void* list) noexcept
{
    auto& r = tRecording;
    void** table = TableOf(list);
    // A list can be gone, and its cell another's by now, when a new one has its address
    if (r.list != list || r.table != table || (r.tableRecord && r.tableRecord->table.load(std::memory_order_acquire) != table)) InitRecording(r, list);
    return r;
}

template <class F> F ListOriginal(void* self, int slot) noexcept
{
    const auto& r = tRecording;
    void** const own = TableOf(self);
    if (r.list == self && r.tableRecord && r.tableRecord->table.load(std::memory_order_acquire) == own) return reinterpret_cast<F>(r.tableRecord->original[slot]);
    if (const ListTable* table = FindTable(own)) return reinterpret_cast<F>(table->original[slot]);
    const size_t type = TypeIndex(static_cast<ID3D12GraphicsCommandList*>(self)->GetType());
    void* original = gSharedOriginal[type][slot].load(std::memory_order_acquire);
    if (!original) original = gSharedOriginal[1 - type][slot].load(std::memory_order_acquire);
    return reinterpret_cast<F>(original);
}

using ResetFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using DispatchFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetPipelineStateFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using SetDescriptorHeapsFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using SetRootSignatureFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using SetTableFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using SetConstantFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetConstantsFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
using CreateComputeFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
using SetResidencyPriorityFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device1*, UINT, ID3D12Pageable* const*, const D3D12_RESIDENCY_PRIORITY*);
using CreateListFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*,
    ID3D12PipelineState*, REFIID, void**);
using CreateList1Fn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device4*, UINT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_FLAGS, REFIID, void**);

HRESULT STDMETHODCALLTYPE HookReset(ID3D12GraphicsCommandList* self, ID3D12CommandAllocator* allocator, ID3D12PipelineState* initial)
{
    const HRESULT result = ListOriginal<ResetFn>(self, kReset)(self, allocator, initial);
    auto& r = tRecording;
    if (!gActive.load(std::memory_order_relaxed))
    {
        if (r.list == self) { r.lastState = nullptr; r.layer = r.first = 0; r.passName = nullptr; }
        return result;
    }
    InitRecording(r, self);
    if (SUCCEEDED(result))
    {
        r.lastState = initial;
        Bind(r, initial);
        r.passName = nullptr;
        if (r.layer) gLayerBinds.fetch_add(1, std::memory_order_relaxed);
    }
    return result;
}
std::atomic<uint64_t> gEvalEpoch{0};
std::atomic<bool> gCudaPaddedSplatLogged{false};
std::atomic<bool> gAbPairActive{false};
std::atomic<bool> gAbPairLaunchCuda{true};
std::atomic<void*> gAbPassUser{nullptr};
std::atomic<AbPassBeginFn> gAbBeginPass{nullptr};
std::atomic<AbPassEndFn> gAbEndPass{nullptr};
thread_local uint64_t tEvalEpoch = 0;
thread_local bool tEvalPadSplat = false;
thread_local bool tEvalWarpTimes = false; // the rewritten warp and XeFG's take turns, or XeFG's stays (WarpTimes.h)
thread_local xefg_warp_times::Root tEvalWarpRoot; // while tEvalWarpTimes: what XeFG has bound, for the warp with another root signature
thread_local bool tEvalAbActive = false;
thread_local bool tEvalLaunchCuda = true;
thread_local void* tEvalPassUser = nullptr;
thread_local AbPassBeginFn tEvalBeginPass = nullptr;
thread_local AbPassEndFn tEvalEndPass = nullptr;

void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* self, ID3D12PipelineState* state)
{
    ID3D12PipelineState* bindState = state;
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        if (r.lastState != state || !state)
        {
            r.lastState = state;
            Bind(r, state);
            r.passName = nullptr;
        }
        if (tEvalBeginPass && state && !r.passName)
            r.passName = r.layer ? kLayers[r.layer - 1].info.program : xefg_wmma::LookupPassName(state);
        if (r.layer) gLayerBinds.fetch_add(1, std::memory_order_relaxed);
        if (tEvalEpoch != 0 && tEvalPadSplat && state && !r.layer)
        {
            if (ID3D12PipelineState* ov = xefg_wmma::PaddedSplatReplacementFor(state))
            {
                bindState = ov;
                if (!gCudaPaddedSplatLogged.exchange(true, std::memory_order_relaxed))
                    Log("cuda_padded_splat", "\"state\":\"active\"");
            }
        }
    }
    ListOriginal<SetPipelineStateFn>(self, kSetPipelineState)(self, bindState);
}
void STDMETHODCALLTYPE HookSetDescriptorHeaps(ID3D12GraphicsCommandList* self, UINT count, ID3D12DescriptorHeap* const* heaps)
{
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        const ID3D12DescriptorHeap* const before = r.heap;
        r.heap = nullptr;
        r.heapNumDescriptors = 0;
        ID3D12DescriptorHeap* rawCbvHeap = nullptr;
        if (heaps)
        {
            const uint64_t curEpoch = gCacheEpoch.load(std::memory_order_acquire);
            for (UINT i = 0; i < count && i < 2; ++i)
            {
                ID3D12DescriptorHeap* rawCandidate = heaps[i];
                if (!rawCandidate) continue;
                // Fast-path: match raw pointer (wrapped or native) before NativeHeap() to avoid per-frame COM QueryInterface.
                if (rawCandidate == tHeapCache.rawHeap && tHeapCache.heap && tHeapCache.epoch == curEpoch && tHeapCache.heapNumDescriptors != 0)
                {
                    rawCbvHeap = rawCandidate;
                    r.heap = tHeapCache.heap;
                    r.heapGpuStart.ptr = tHeapCache.heapGpuStart;
                    r.heapCpuStart.ptr = tHeapCache.heapCpuStart;
                    r.heapNumDescriptors = tHeapCache.heapNumDescriptors;
                    break;
                }
                const D3D12_DESCRIPTOR_HEAP_DESC rawDesc = rawCandidate->GetDesc();
                if (rawDesc.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    continue;
                // cudawrap.1: ReShade (with add-ons like RenoDX) or Special K may wrap ID3D12DescriptorHeap.
                // Unwrap to the native runtime heap on cache miss so CUDA tensor-core dispatch stays active.
                ID3D12DescriptorHeap* candidate = rawCandidate;
                ComPtr<ID3D12DescriptorHeap> unwrappedHeap;
                if (ID3D12DescriptorHeap* nh = NativeHeap(rawCandidate))
                {
                    unwrappedHeap.Attach(nh);
                    candidate = unwrappedHeap.Get();
                }
                if (candidate == tHeapCache.heap && tHeapCache.epoch == curEpoch && tHeapCache.heapNumDescriptors != 0)
                {
                    rawCbvHeap = rawCandidate;
                    r.heap = candidate;
                    r.heapGpuStart.ptr = tHeapCache.heapGpuStart;
                    r.heapCpuStart.ptr = tHeapCache.heapCpuStart;
                    r.heapNumDescriptors = tHeapCache.heapNumDescriptors;
                    break;
                }
                const D3D12_DESCRIPTOR_HEAP_DESC desc = (candidate == rawCandidate) ? rawDesc : candidate->GetDesc();
                if (desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                {
                    rawCbvHeap = rawCandidate;
                    r.heap = candidate;
                    if (desc.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)
                    {
                        r.heapGpuStart = candidate->GetGPUDescriptorHandleForHeapStart();
                        r.heapCpuStart = candidate->GetCPUDescriptorHandleForHeapStart();
                        r.heapNumDescriptors = desc.NumDescriptors;
                    }
                    break;
                }
            }
        }
        if (r.heap) tHeapCache.BindHeap(rawCbvHeap, r.heap, r.heapGpuStart.ptr, r.heapCpuStart.ptr, r.heapNumDescriptors);
        if (tEvalWarpTimes && self == tEvalList && r.heap != before) tEvalWarpRoot.Heap();
    }
    ListOriginal<SetDescriptorHeapsFn>(self, kSetDescriptorHeaps)(self, count, heaps);
}
void STDMETHODCALLTYPE HookSetComputeRootSignature(ID3D12GraphicsCommandList* self, ID3D12RootSignature* signature)
{
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        r.tableMask = 0;
        r.constantMask = 0;
        if (tEvalWarpTimes && self == tEvalList) tEvalWarpRoot.Signature(signature);
    }
    ListOriginal<SetRootSignatureFn>(self, kSetComputeRootSignature)(self, signature);
}
void STDMETHODCALLTYPE HookSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* self, UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table)
{
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        if (index < 2) { r.tables[index] = table; r.tableMask |= 1u << index; }
        if (tEvalWarpTimes && self == tEvalList) tEvalWarpRoot.Table(index, table);
    }
    ListOriginal<SetTableFn>(self, kSetComputeRootDescriptorTable)(self, index, table);
}
void STDMETHODCALLTYPE HookSetComputeRoot32BitConstant(ID3D12GraphicsCommandList* self, UINT index, UINT value, UINT offset)
{
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        if (index == 2 && offset < 12) { r.constants[offset] = value; r.constantMask |= 1u << offset; }
        if (tEvalWarpTimes && self == tEvalList) tEvalWarpRoot.Constants(index, 1u, &value, offset);
    }
    ListOriginal<SetConstantFn>(self, kSetComputeRoot32BitConstant)(self, index, value, offset);
}
void STDMETHODCALLTYPE HookSetComputeRoot32BitConstants(ID3D12GraphicsCommandList* self, UINT index, UINT count, const void* values, UINT offset)
{
    if (gActive.load(std::memory_order_relaxed))
    {
        auto& r = Track(self);
        if (index == 2 && values && count && offset < 12 && count <= 12 - offset)
        {
            std::memcpy(r.constants + offset, values, size_t(count)*4);
            r.constantMask |= ((1u << count) - 1u) << offset;
        }
        if (tEvalWarpTimes && self == tEvalList) tEvalWarpRoot.Constants(index, count, values, offset);
    }
    ListOriginal<SetConstantsFn>(self, kSetComputeRoot32BitConstants)(self, index, count, values, offset);
}

// Each reason is logged once, with the layer that met it first.
enum Reason : uint32_t { kShape = 1, kBindings = 2, kConstants = 4, kHeap = 8, kObject = 16, kLaunch = 32 };
std::atomic<uint32_t> gReasonsLogged{};
void Fallback(Reason reason, const char* text, const Layer& layer) noexcept
{
    gFallbacks.fetch_add(1, std::memory_order_relaxed);
    if (!(gReasonsLogged.fetch_or(reason) & reason))
        try { Log("cuda_dispatch_fallback", std::string("\"reason\":\"") + text + "\",\"program\":\"" + layer.info.program + "\""); }
        catch (...) {}
}

// cudafault.1: a fault inside the driver while recording turns the route off for the rest of the session; this
// Dispatch and every later one run the DXIL port.
std::atomic<bool> gFaultLogged{};
void RuntimeFault(const char* where) noexcept
{
    gActive.store(false, std::memory_order_release);
    if (gFaultLogged.exchange(true)) return;
    try
    {
        char code[16]{};
        snprintf(code, sizeof(code), "0x%08lX", gFaultCode.load(std::memory_order_relaxed));
        Log("cuda_route_fault", std::string("\"call\":\"") + where + "\",\"code\":\"" + code + "\",\"route\":\"off\"");
    }
    catch (...) {}
}

// The CUDA handle of descriptor `offset` of a table in the heap the list has bound (tHeapCache.BindHeap before it)
bool DescriptorHandle(const Recording& r, D3D12_GPU_DESCRIPTOR_HANDLE table, uint32_t offset, int type, uint64_t& handle) noexcept
{
    const auto gpuStart = r.heapGpuStart;
    const auto cpuStart = r.heapCpuStart;
    if (table.ptr < gpuStart.ptr || (table.ptr - gpuStart.ptr) % gIncrement) return false;
    const uint64_t index = (table.ptr - gpuStart.ptr)/gIncrement + offset;
    if (index >= r.heapNumDescriptors) return false;
    const uint64_t cacheKey = ((index + 1ull) << 1) | uint64_t(type & 1);
    auto& slot = tHeapCache.descCache[size_t((cacheKey * 0x9E3779B97F4A7C15ull) >> 58) & (kDescCacheSlots - 1)];
    if (slot.key == cacheKey && slot.handle)
    {
        handle = slot.handle;
        return true;
    }
    DescriptorObject request{sizeof(DescriptorObject), 0, gDevice, type, {SIZE_T(cpuStart.ptr + index*gIncrement)}, 0};
    const int result = GuardedObject(gNvapi.object, &request);
    if (result == kNvFault) RuntimeFault("descriptor_object");
    if (result != 0 || !request.handle) return false;
    slot = {cacheKey, request.handle};
    handle = request.handle;
    return true;
}

// The layer's Dispatch as a CUDA launch on the same descriptors. False keeps the Dispatch.
bool Launch(ID3D12GraphicsCommandList* list, Recording& r, UINT x, UINT y, UINT z) noexcept
{
    if ((gCudaLayerOffMask.load(std::memory_order_relaxed) & (1u << (r.layer - 1))) != 0u)
        return false;
    const Layer& layer = kLayers[r.layer - 1];
    if (z != layer.groupsZ || !x || !y || x > 65535 || y > 65535) { Fallback(kShape, "dispatch_shape", layer); return false; }
    if ((r.tableMask & 3u) != 3u || !r.heap) { Fallback(kBindings, "bindings_incomplete", layer); return false; }
    if ((r.constantMask & layer.constants) != layer.constants) { Fallback(kConstants, "constants_incomplete", layer); return false; }
    if (!r.heapNumDescriptors) { Fallback(kHeap, "heap_type", layer); return false; }
    const ScopedOwnTable ownTable(list);
    // Keep the raw (possibly wrapped) heap only when the native heap is unchanged; otherwise clear it so the
    // SetDescriptorHeaps fast path cannot pair a stale wrapper pointer with a different native heap.
    tHeapCache.BindHeap(r.heap == tHeapCache.heap ? tHeapCache.rawHeap : nullptr,
        r.heap, r.heapGpuStart.ptr, r.heapCpuStart.ptr, r.heapNumDescriptors);
    auto& replay = tHeapCache.layerCache[r.layer - 1];
    if (replay.heap == r.heap && replay.table0 == r.tables[0].ptr && replay.table1 == r.tables[1].ptr &&
        replay.x == x && replay.y == y)
    {
        // Fast replay path: reuse resolved texture/surface handles and grid dimensions, updating only dynamic root constants.
        std::memcpy(replay.params.constants, r.constants, sizeof(replay.params.constants));
        const int launched = GuardedLaunch(gNvapi.launch, list, gKernels[layer.kernel],
            replay.gridX, replay.gridY, layer.gridZ, &replay.params, sizeof(replay.params));
        if (launched == kNvFault) RuntimeFault("launch");
        if (launched != 0) { Fallback(kLaunch, "launch", layer); return false; }
        NoteLaunchForCrashLatch(gLaunches.fetch_add(1, std::memory_order_relaxed) + 1);
        return true;
    }
    const auto object = [&r](D3D12_GPU_DESCRIPTOR_HANDLE table, uint32_t offset, int type, uint64_t& handle) {
        return DescriptorHandle(r, table, offset, type, handle);
    };
    XefgCudaParams params{};
    const bool flow = layer.family == Family::Flow;
    if (!object(r.tables[0], 0, kTextureObject, params.input)
        || (layer.family == Family::Decoder && !object(r.tables[0], 1, kTextureObject, params.skip))
        || !object(r.tables[0], flow ? 1 : 2, kSurfaceObject, params.output)
        || !object(r.tables[1], 0, kTextureObject, params.weights)
        || !object(r.tables[1], 1, kTextureObject, params.scale)
        || !object(r.tables[1], 2, kTextureObject, params.bias))
    { Fallback(kObject, "descriptor_object", layer); return false; }
    params.limitW = x*layer.intelW;
    params.limitH = y*layer.intelH;
    std::memcpy(params.constants, r.constants, sizeof(params.constants));
    const uint32_t gridX = (params.limitW + layer.tileW - 1)/layer.tileW, gridY = (params.limitH + layer.tileH - 1)/layer.tileH;
    replay = {r.heap, r.tables[0].ptr, r.tables[1].ptr, x, y, gridX, gridY, params};
    const int launched = GuardedLaunch(gNvapi.launch, list, gKernels[layer.kernel], gridX, gridY, layer.gridZ, &params, sizeof(params));
    if (launched == kNvFault) RuntimeFault("launch");
    if (launched != 0) { Fallback(kLaunch, "launch", layer); return false; }
    NoteLaunchForCrashLatch(gLaunches.fetch_add(1, std::memory_order_relaxed) + 1);
    return true;
}

// ---- The U-Net as one chain (CudaChain.h) ---------------------------------------------------------------
// XEFG_CUDA_CHAIN (1 or 0) over OptiScaler.ini [XeFG] CudaChain. Off unless asked for: no card has compared it yet.
bool ChainAsked() noexcept
{
    static const int env = [] {
        wchar_t v[8]{};
        const DWORD n = GetEnvironmentVariableW(L"XEFG_CUDA_CHAIN", v, static_cast<DWORD>(std::size(v)));
        return n == 1 && (v[0] == L'0' || v[0] == L'1') ? int(v[0] - L'0') : -1;
    }();
    return env >= 0 ? env == 1 : Plugin::options.cudaChain.load(std::memory_order_relaxed);
}

// The list the recording thread is at, its buffers and NVAPI's launches in it, under gChainMutex
struct ChainGpu
{
    struct Buffer
    {
        ComPtr<ID3D12Resource> resource;
        const uint32_t* words{};   // of a readback one, mapped as long as it lives
        explicit operator bool() const noexcept { return resource != nullptr; }
    };
    ID3D12GraphicsCommandList* list{};
    std::vector<unsigned char> fatbin;
    std::string why;
    bool latched{};   // the crash latch watches the chain's first launches

    bool Create(uint64_t bytes, bool readback, Buffer& out)
    {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = readback ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // New memory is zero, which the tensors' borders count on
        if (FAILED(gDevice->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&out.resource))))
            return false;
        out.resource->SetName(L"XeMFG U-Net chain");
        void* mapped{};
        if (readback && FAILED(out.resource->Map(0, nullptr, &mapped))) { out.resource.Reset(); return false; }
        out.words = static_cast<const uint32_t*>(mapped);
        return true;
    }
    uint64_t Address(const Buffer& buffer) const { return buffer.resource->GetGPUVirtualAddress(); }
    const uint32_t* Words(const Buffer& buffer) const { return buffer.words; }
    void Copy(Buffer& to, Buffer& from, uint64_t bytes) { list->CopyBufferRegion(to.resource.Get(), 0, from.resource.Get(), 0, bytes); }
    void Barrier()
    {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &barrier);
    }
    // From xefg_cuda_chain.fatbin beside the layers' own kernels
    void* Kernel(const char* name, uint32_t threads)
    {
        if (fatbin.empty())
        {
            std::ifstream file(MfgKernels::ProgramsDirectory() / L"xefg_cuda_chain.fatbin", std::ios::binary);
            fatbin.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            if (fatbin.empty()) { why = "xefg_cuda_chain.fatbin isn't in xefg_mfg_programs, or can't be read"; return nullptr; }
        }
        if (std::string_view(reinterpret_cast<const char*>(fatbin.data()), fatbin.size()).find(name) == std::string_view::npos)
        { why = "xefg_cuda_chain.fatbin doesn't have it"; return nullptr; }
        void* kernel{};
        const int created = GuardedCreate(gNvapi.create, gDevice, fatbin.data(), uint32_t(fatbin.size()), name, &kernel, threads);
        if (created == kNvFault) RuntimeFault("chain_create");
        if (created == 0 && kernel) return kernel;
        why = "the driver doesn't make it (" + std::to_string(created) + ")";
        return nullptr;
    }
    bool Launch(void* kernel, uint32_t x, uint32_t y, uint32_t z, const void* args, uint32_t bytes)
    {
        const int launched = GuardedLaunch(gNvapi.launch, list, kernel, x, y, z, args, bytes);
        if (launched == kNvFault) RuntimeFault("chain_launch");
        if (launched != 0) return false;
        const uint64_t count = gLaunches.fetch_add(1, std::memory_order_relaxed) + 1;
        if (!std::exchange(latched, true)) RearmCrashLatch(count);
        else NoteLaunchForCrashLatch(count);
        return true;
    }
    void Retire(Buffer&& buffer)
    {
        if (buffer.words) buffer.resource->Unmap(0, nullptr);
        buffer.words = nullptr;
        if (buffer.resource) DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(buffer.resource)));
    }
    void Log(const std::string& fields) const { xefg_cuda::Log("cuda_chain", fields); }
    const std::string& Why() const { return why; }
};
std::mutex gChainMutex;
// Never destroyed: the process may end with the device already gone
ChainGpu& gChainGpu = *new ChainGpu;
xefg_cuda_chain::Chain<ChainGpu>& gChain = *new xefg_cuda_chain::Chain<ChainGpu>(gChainGpu);
thread_local xefg_cuda_chain::Pass tChainPass;
std::atomic<bool> gChainMeasureSuspended{};

// Whether the Dispatch is a U-Net layer's inside an Execute that may use the chain, with all it needs bound
bool ChainStep(const Recording& r, UINT x, UINT y, UINT z, xefg_cuda_chain::Step& step) noexcept
{
    if (!tEvalEpoch || !tChainPass.asked) return false;
    const Layer& layer = kLayers[r.layer - 1];
    if (layer.family == Family::Flow || z != layer.groupsZ || !x || !y || (r.tableMask & 3u) != 3u || !r.heap || !r.heapNumDescriptors)
        return false;
    step = {r.layer, x, y, (r.constantMask & 1u) ? r.constants[0] : 0, (r.constantMask & 2u) ? r.constants[1] : 0};
    return true;
}
template <class F> auto WithChain(ID3D12GraphicsCommandList* list, const Recording& r, F&& f) noexcept
{
    using xefg_cuda_chain::Bound;
    const auto resolve = [&r](Bound what, uint64_t& handle) {
        switch (what)
        {
        case Bound::Input: return DescriptorHandle(r, r.tables[0], 0, kTextureObject, handle);
        case Bound::Skip: return DescriptorHandle(r, r.tables[0], 1, kTextureObject, handle);
        case Bound::Output: return DescriptorHandle(r, r.tables[0], 2, kSurfaceObject, handle);
        case Bound::Weights: return DescriptorHandle(r, r.tables[1], 0, kTextureObject, handle);
        case Bound::Scale: return DescriptorHandle(r, r.tables[1], 1, kTextureObject, handle);
        case Bound::Bias: return DescriptorHandle(r, r.tables[1], 2, kTextureObject, handle);
        }
        return false;
    };
    try
    {
        std::lock_guard lock(gChainMutex);
        gChainGpu.list = list;
        tHeapCache.BindHeap(r.heap == tHeapCache.heap ? tHeapCache.rawHeap : nullptr,
            r.heap, r.heapGpuStart.ptr, r.heapCpuStart.ptr, r.heapNumDescriptors);
        return f(resolve);
    }
    catch (...)
    {
        // Out of memory: the layers' own kernels do this Execute, and one left half done turns the chain off at its end
        if (tChainPass.mode != xefg_cuda_chain::Pass::Mode::Replacing) tChainPass = {};
        return false;
    }
}

// A U-Net layer, before its Dispatch. True: leave it out
bool ChainBefore(ID3D12GraphicsCommandList* list, const Recording& r, const xefg_cuda_chain::Step& step) noexcept
{
    using namespace xefg_unet_chain;
    if (step.layer == kUNetDefs[0].layerIdx && tChainPass.mode == xefg_cuda_chain::Pass::Mode::None)
    {
        xefg_dp4a_port::NextUNet();
        tChainPass.sizeScale = xefg_dp4a_port::WantedUNetScale();
        tChainPass.side = xefg_dp4a_port::IsSideUNet();
        tChainPass.deep = &xefg_dp4a_port::TakeDeepLayers;
    }
    return WithChain(list, r, [&](const auto& resolve) {
        if (!gChain.Before(tChainPass, step, resolve)) return false;
        if (uint32_t wholeW, wholeH, w, h; step.layer == kUNetDefs[kUNetSteps - 1u].layerIdx && gChain.Sizes(wholeW, wholeH, w, h))
            xefg_dp4a_port::ReportUNetSizes(wholeW, wholeH, w, h);
        return true;
    });
}

// A flow net's first layer, at its Dispatch or right after it. True: its kernel did it, leave the Dispatch out
bool ChainFirst(ID3D12GraphicsCommandList* list, const Recording& r, UINT x, UINT y, UINT z, bool after) noexcept
{
    using namespace xefg_cuda_chain;
    const FirstLayer& layer = kFirstLayers[r.first - 1];
    if (!tEvalEpoch || !tChainPass.wanted || z != layer.groupsZ || !x || !y || x > 65535 || y > 65535 || (r.tableMask & 3u) != 3u ||
        !r.heap || !r.heapNumDescriptors || (r.constantMask & kFirstConstants) != kFirstConstants)
        return false;
    return WithChain(list, r, [&](const auto&) {
        FirstLaunch launch = FirstLaunchOf(x, y, r.constants);
        XefgCudaParams& p = launch.params;
        if (!DescriptorHandle(r, r.tables[0], 0, kTextureObject, p.input) || !DescriptorHandle(r, r.tables[0], 1, kSurfaceObject, p.output) ||
            !DescriptorHandle(r, r.tables[1], 0, kTextureObject, p.weights) || !DescriptorHandle(r, r.tables[1], 1, kTextureObject, p.scale) ||
            !DescriptorHandle(r, r.tables[1], 2, kTextureObject, p.bias))
            return false;
        if (!after) return gChain.BeforeFirst(tChainPass, layer, launch);
        gChain.AfterFirst(tChainPass, layer, launch);
        return true;
    });
}

// The warp by the rewritten program or by XeFG's, whichever's turn it is. lastState is only what's bound while every hook is there and on
bool WarpInTurn(ID3D12GraphicsCommandList* list, const Recording& r, UINT x, UINT y, UINT z, bool mayTime) noexcept
{
    if (!tEvalWarpTimes || !tEvalEpoch || r.list != list || r.layer || r.first || r.table != TableOf(list) || !gActive.load(std::memory_order_acquire) ||
        !(r.tableRecord ? r.tableRecord->complete.load(std::memory_order_acquire) : r.tableHooked))
        return false;
    const xefg_warp_times::Commands commands{ ListOriginal<SetPipelineStateFn>(list, kSetPipelineState), ListOriginal<DispatchFn>(list, kDispatch),
        ListOriginal<SetRootSignatureFn>(list, kSetComputeRootSignature), ListOriginal<SetTableFn>(list, kSetComputeRootDescriptorTable),
        ListOriginal<SetConstantsFn>(list, kSetComputeRoot32BitConstants) };
    return xefg_warp_times::Dispatch(list, commands, r.lastState, tEvalWarpRoot, x, y, z, mayTime, "cuda");
}

// Only through a table that carries every hook: a recognized pipeline state seen by our SetPipelineState
// is then the one the Dispatch runs. A retired own table (complete false) never launches.
void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* self, UINT x, UINT y, UINT z)
{
    auto& r = tRecording;
    const bool recordPass = (tEvalEpoch != 0 && tEvalBeginPass && tEvalEndPass);
    if (recordPass)
    {
        const char* passName = nullptr;
        if (r.list == self)
        {
            if (r.passName)
                passName = r.passName;
            else if (r.layer)
                passName = kLayers[r.layer - 1].info.program;
            else if (r.lastState)
                passName = xefg_wmma::LookupPassName(r.lastState);
        }
        tEvalBeginPass(tEvalPassUser, self, passName ? passName : "unnamed");
    }
    bool launched = false;
    const bool allowCuda = !tEvalAbActive || tEvalLaunchCuda;
    xefg_cuda_chain::Step step;
    bool chainStep = false, chainFirst = false;   // a U-Net layer's Dispatch the chain watches, a flow net's first layer
    if (allowCuda && r.list == self && (r.layer || r.first) && r.table == TableOf(self) && gActive.load(std::memory_order_acquire))
    {
        if ((r.tableRecord && r.tableRecord->complete.load(std::memory_order_acquire)) || (!r.tableRecord && r.tableHooked))
        {
            chainFirst = r.first != 0;
            chainStep = !chainFirst && ChainStep(r, x, y, z, step);
            launched = chainFirst ? ChainFirst(self, r, x, y, z, false) : chainStep && ChainBefore(self, r, step);
            if (launched) chainStep = chainFirst = false;
            else if (!chainFirst) launched = Launch(self, r, x, y, z);
        }
    }
    if (!launched && !WarpInTurn(self, r, x, y, z, !recordPass))
        ListOriginal<DispatchFn>(self, kDispatch)(self, x, y, z);
    if (chainStep)
        WithChain(self, r, [&](const auto& resolve) { gChain.After(tChainPass, resolve); return true; });
    else if (chainFirst)
        ChainFirst(self, r, x, y, z, true);
    if (recordPass)
        tEvalEndPass(tEvalPassUser, self);
}

const std::array<void*, kVtableSlots>& ListHooks() noexcept
{
    static const auto hooks = [] {
        std::array<void*, kVtableSlots> h{};
        h[kReset] = reinterpret_cast<void*>(&HookReset);
        h[kDispatch] = reinterpret_cast<void*>(&HookDispatch);
        h[kSetPipelineState] = reinterpret_cast<void*>(&HookSetPipelineState);
        h[kSetDescriptorHeaps] = reinterpret_cast<void*>(&HookSetDescriptorHeaps);
        h[kSetComputeRootSignature] = reinterpret_cast<void*>(&HookSetComputeRootSignature);
        h[kSetComputeRootDescriptorTable] = reinterpret_cast<void*>(&HookSetComputeRootDescriptorTable);
        h[kSetComputeRoot32BitConstant] = reinterpret_cast<void*>(&HookSetComputeRoot32BitConstant);
        h[kSetComputeRoot32BitConstants] = reinterpret_cast<void*>(&HookSetComputeRoot32BitConstants);
        return h;
    }();
    return hooks;
}

// The image address lies in: its file name, and whether it is in the system directory.
bool ImageOf(const void* address, std::array<wchar_t, MAX_PATH>& path, const wchar_t*& leaf, bool& system) noexcept
{
    HMODULE owner{};
    std::array<wchar_t, MAX_PATH> directory{};
    if (!address || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            static_cast<LPCWSTR>(address), &owner))
        return false;
    const DWORD length = GetModuleFileNameW(owner, path.data(), DWORD(path.size()));
    const UINT systemLength = GetSystemDirectoryW(directory.data(), UINT(directory.size()));
    if (!length || length >= path.size() || !systemLength || systemLength >= directory.size()) return false;
    const wchar_t* slash = wcsrchr(path.data(), L'\\');
    if (!slash) return false;
    system = size_t(slash - path.data()) == systemLength && !_wcsnicmp(path.data(), directory.data(), systemLength);
    leaf = slash + 1;
    return true;
}

// The system runtime's image (System32): its list tables are shared by its lists and never copied per list.
bool SystemRuntimeImage(const void* address) noexcept
{
    std::array<wchar_t, MAX_PATH> path{};
    const wchar_t* leaf{};
    bool system{};
    return ImageOf(address, path, leaf, system) && system && (!_wcsicmp(leaf, L"D3D12Core.dll") || !_wcsicmp(leaf, L"d3d12.dll"));
}

// The runtime's own device: its vtable and the QueryInterface it starts with are in D3D12Core.dll (the system's or
// an Agility SDK copy) or the system's d3d12.dll. A wrapper (ReShade, Streamline, the debug layer) keeps them in
// its own image; owner names it.
bool RuntimeDevice(ID3D12Device* device, std::string& owner) noexcept
{
    void** table = *reinterpret_cast<void***>(device);
    const std::array<const void*, 2> addresses{table, table ? table[0] : nullptr};
    for (const void* address : addresses)
    {
        std::array<wchar_t, MAX_PATH> path{};
        const wchar_t* leaf{};
        bool system{};
        if (!ImageOf(address, path, leaf, system)) { owner = "not_an_image"; return false; }
        if (!_wcsicmp(leaf, L"D3D12Core.dll") || (system && !_wcsicmp(leaf, L"d3d12.dll")) || single_overlay::native::TakesDebugLayer(leaf)) continue;
        owner.clear();
        for (; *leaf && owner.size() < 64; ++leaf) owner += *leaf >= 0x20 && *leaf < 0x7F && *leaf != L'"' && *leaf != L'\\' ? char(*leaf) : '?';
        return false;
    }
    return true;
}

// The runtime's device behind the one the provider holds. A wrapper (ReShade, Streamline, Special K) is seen through
// with its public unwrap contract, else through a device child it does not wrap (a fence reports the device that
// created it). The route then works on that device's own objects, under the wrapper: the wrapper's tables are never
// written and the provider's lists are not created through it. (Behind ReShade + RenoDX in Witcher 3, patching
// ReShade's device table and re-creating the lists through it ended in a double free in ReShade's descriptor-heap
// bookkeeping during XeFG's initialization, board #396; every list it returned carried ReShade's table and was
// refused anyway.)
bool ResolveNative(ID3D12Device* device, ComPtr<ID3D12Device>& native, std::string& owner, const char*& how) noexcept
{
    how = "runtime";
    if (RuntimeDevice(device, owner)) { native = device; return true; }
    std::string ignored;
    ComPtr<ID3D12Device> candidate;
    if (single_overlay::native::Unwrap(device, candidate) && candidate && RuntimeDevice(candidate.Get(), ignored))
    { how = "unwrap"; native = std::move(candidate); return true; }
    ComPtr<ID3D12Fence> fence;
    candidate.Reset();
    if (SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))
        && SUCCEEDED(fence->GetDevice(IID_PPV_ARGS(&candidate))) && candidate && RuntimeDevice(candidate.Get(), ignored))
    { how = "fence"; native = std::move(candidate); return true; }
    return false;
}

// cudaowner.1 (board #431): where a refused provider list's table (or its creator) lies, "image.dll+0xRVA protect", else
// its memory kind and protection. Read-only; adoption is unchanged.
std::string Where(const void* address)
{
    MEMORY_BASIC_INFORMATION memory{};
    if (!address || VirtualQuery(address, &memory, sizeof(memory)) != sizeof(memory) || memory.State != MEM_COMMIT) return "unreadable";
    char tail[48];
    sprintf_s(tail, "+0x%llx 0x%lx", static_cast<unsigned long long>(uintptr_t(address) - uintptr_t(memory.AllocationBase)), memory.Protect);
    std::array<wchar_t, MAX_PATH> path{};
    const wchar_t* leaf{};
    bool system{};
    std::string out = memory.Type == MEM_PRIVATE ? "private" : memory.Type == MEM_MAPPED ? "mapped" : "image";
    if (memory.Type == MEM_IMAGE && ImageOf(address, path, leaf, system))
        for (out = system ? "System32/" : ""; *leaf && out.size() < 80; ++leaf) out += *leaf >= 0x20 && *leaf < 0x7F && *leaf != L'"' && *leaf != L'\\' ? char(*leaf) : '?';
    return out + tail;
}

// dredtable.1: a class table of the device's own runtime: the table and the slots the route hooks lie in the image
// of the runtime's device table (gRuntime*, set at Install), and each slot is that runtime's code or the route's hook
// (the table was hooked for an earlier list). A wrapper's or another module's table never matches.
bool RuntimeClassTable(void** table) noexcept // gMutex held
{
    const auto inRuntime = [](const void* address) {
        const auto at = reinterpret_cast<uintptr_t>(address);
        return at >= gRuntimeBegin && at < gRuntimeEnd;
    };
    if (!gRuntimeBegin || !inRuntime(table) || !inRuntime(table + kSetComputeRoot32BitConstants) || !inRuntime(table[0])) return false;
    const auto& hooks = ListHooks();
    for (int slot : kListSlots)
        if (table[slot] != hooks[slot] && !inRuntime(table[slot])) return false;
    return true;
}

// Hooks the table the list keeps (its first Reset has happened). Null on success, else the reason.
const char* AdoptList(ID3D12GraphicsCommandList* list, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* temporary) noexcept // gMutex held
{
    void** table = *reinterpret_cast<void***>(list);
    constexpr size_t needed = (kSetComputeRoot32BitConstants + 1)*sizeof(void*);
    MEMORY_BASIC_INFORMATION memory{};
    if (!table || reinterpret_cast<uintptr_t>(table) % alignof(void*) || VirtualQuery(table, &memory, sizeof(memory)) != sizeof(memory)
        || memory.State != MEM_COMMIT || memory.RegionSize < needed
        || reinterpret_cast<uintptr_t>(table) - reinterpret_cast<uintptr_t>(memory.BaseAddress) > memory.RegionSize - needed)
        return "table_memory";
    // Shared: a runtime's class table (image data) that the runtime's lists keep: the system runtime's, or
    // (dredtable.1) the device's Agility runtime's while it intercepts every call. With DRED on (Wuthering Waves
    // asks for SDK 618 and enables it, board #431; Witcher 3's 619 does the same with DRED forced on, tests/xess_cuda
    // --dred), each list keeps a class table in the runtime's .data after its first Reset. Own: a fast-path Agility
    // list's table, committed private read-write memory inside the list object (list + 0x5C8 with SDK 619). Any other
    // table is not written, above all the Agility image table a fast-path list starts on (copied into every game
    // list's own table): such a list has left it by its first Reset, which happens before this call.
    const auto at = reinterpret_cast<uintptr_t>(table), object = reinterpret_cast<uintptr_t>(list);
    const bool system = memory.Type == MEM_IMAGE && SystemRuntimeImage(table);
    const bool runtimeClass = !system && memory.Type == MEM_IMAGE && RuntimeClassTable(table);
    // The wrapper the provider's device came through keeps its command list table in its own image. Unlike an
    // Agility runtime's image table, a wrapper's table is not copied per list: its lists keep it and forward to
    // the native list, so patching its slots is stable. HookSlot raises the page protection for each write.
    const bool wrapperClass = !system && !runtimeClass && memory.Type == MEM_IMAGE
        && at >= gWrapperBegin && at < gWrapperEnd;
    const bool shared = system || runtimeClass || wrapperClass;
    const bool own = memory.Type == MEM_PRIVATE && memory.Protect == PAGE_READWRITE && at > object && at - object < 0x10000;
    if (!shared && !own) return memory.Type == MEM_IMAGE ? "table_runtime_image" : "table_unknown";
    const bool writable = memory.Protect == PAGE_READWRITE || memory.Protect == PAGE_EXECUTE_READWRITE
        || memory.Protect == PAGE_WRITECOPY || memory.Protect == PAGE_EXECUTE_WRITECOPY;
    ListTable* record = FindTable(table);
    if (record && record->complete.load(std::memory_order_acquire))
        return shared && record->shared ? nullptr : "table_in_use"; // a shared table hooked for an earlier list
    if (record && record->list) return "table_in_use";
    const bool added = !record;
    if (added && !(record = gTables.Room(table))) return "table_capacity";
    const auto& hooks = ListHooks();
    auto& sharedOriginal = gSharedOriginal[TypeIndex(type)];
    std::array<void*, kVtableSlots> original{};
    for (int slot : kListSlots)
    {
        void* current = table[slot];
        // A copy of a hooked shared table: our pointer there forwards to that table's original.
        if (current == hooks[slot]) current = sharedOriginal[slot].load(std::memory_order_acquire);
        if (!current) return "table_original";
        original[slot] = current;
    }
    if (shared)
        for (int slot : kListSlots)
        {
            void* expected{};
            sharedOriginal[slot].compare_exchange_strong(expected, original[slot], std::memory_order_acq_rel);
        }
    record->original = original;
    record->shared = shared;
    record->runtimeClass = runtimeClass;
    if (added) gTables.Put(*record, table);
    record->gone = false;
    if (!shared)
    {
        list->AddRef();
        record->list = list;
        if (temporary) { temporary->AddRef(); record->allocator = temporary; }
    }
    PinCudaRouteModule();
    for (int slot : kListSlots)
        if (!HookSlot(&table[slot], record->original[slot], hooks[slot], !writable)) return "table_exchange";
    record->complete.store(true, std::memory_order_release);
    return nullptr;
}

// A list's own table gets its originals back and its list is released. False: another module chained to one
// of our hooks there, so that table stays hooked and its list held.
bool Retire(ListTable& record) noexcept // gMutex held
{
    if (!record.list) return true;
    record.complete.store(false, std::memory_order_release);
    void** table = record.table.load(std::memory_order_relaxed);
    const auto& hooks = ListHooks();
    bool restored = true;
    for (int slot : kListSlots)
    {
        InterlockedCompareExchangePointer(&table[slot], record.original[slot], hooks[slot]);
        restored = restored && table[slot] == record.original[slot];
    }
    if (!restored) return false;
    record.gone = record.list->Release() == 0;
    record.list = nullptr;
    if (record.allocator) record.allocator->Release();
    record.allocator = nullptr;
    return true;
}

// Lists only the route still holds (the provider released them).
void RetireDropped() noexcept // gMutex held
{
    for (auto& record : gTables)
        if (record.list)
        {
            record.list->AddRef();
            if (record.list->Release() == 1) Retire(record);
        }
}

// Lists are adopted while the route is disabled too: the dispatch gate decides whether their Dispatches launch, so
// turning the route on later takes effect without a new provider context.
bool Routable(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type) noexcept
{
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return false;
    ComPtr<IUnknown> identity;
    return SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&identity))) && identity.Get() == gDeviceIdentity;
}

std::atomic<uint32_t> gListRefusals{};
void AdoptCreated(ID3D12GraphicsCommandList* list, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* temporary,
    const char* created, const void* caller) noexcept
{
    const char* failure{};
    bool shared{}, runtimeClass{};
    size_t held{};
    {
        std::lock_guard lock(gMutex);
        RetireDropped();
        failure = AdoptList(list, type, temporary);
        if (const ListTable* table = FindTable(*reinterpret_cast<void***>(list))) { shared = table->shared; runtimeClass = table->runtimeClass; }
        for (const auto& table : gTables) held += table.list != nullptr;
    }
    try
    {
        const std::string fields = std::string("\"created\":\"") + created + "\",\"type\":\"" +
            (type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : "direct") + "\"";
        if (!failure)
            Log("cuda_list", fields + ",\"table\":\"" + (runtimeClass ? "runtime_class" : shared ? "shared" : "own") + "\",\"held\":" + std::to_string(held));
        else if (gListRefusals.fetch_add(1) < 8)
            Log("cuda_list_refused", fields + ",\"reason\":\"" + failure + "\",\"table\":\"" + Where(*reinterpret_cast<void***>(list)) +
                "\",\"caller\":\"" + Where(caller) + "\"");
    }
    catch (...) {}
}

bool FromProvider(const void* address) noexcept
{
    const auto at = reinterpret_cast<uintptr_t>(address);
    return at >= gProviderBegin && at < gProviderEnd;
}
bool FromWrapper(const void* address) noexcept
{
    const auto at = reinterpret_cast<uintptr_t>(address);
    return at >= gWrapperBegin && at < gWrapperEnd;
}

// A runtime device call the provider made. Directly (caller in its image), or through the wrapper of the device it
// holds: the wrapper's image calls the runtime, and the first frame outside that image is the provider's. Anything
// else the wrapper forwards (the game's calls, the wrapper's own objects) is passed through. The provider's lists are
// adopted only on this rule; pipeline states also on the provider's frame further up (OriginOf).
using CallerKind = xefg_cuda_policy::ProviderCallerKind;
CallerKind ClassifyProviderCall(const void* caller) noexcept
{
    if (FromProvider(caller)) return CallerKind::ProviderStrict;
    std::array<void*, xefg_cuda_policy::kProviderStackWalkDepth> frames{};
    const USHORT count = RtlCaptureStackBackTrace(1, USHORT(frames.size()), frames.data(), nullptr);
    std::array<uintptr_t, xefg_cuda_policy::kProviderStackWalkDepth> addrs{};
    for (USHORT i = 0; i < count; ++i)
        addrs[i] = reinterpret_cast<uintptr_t>(frames[i]);
    CallerKind kind = xefg_cuda_policy::ClassifyProviderStack(
        reinterpret_cast<uintptr_t>(caller), addrs.data(), count,
        gProviderBegin, gProviderEnd, gWrapperBegin, gWrapperEnd, /*calledFromFallback=*/false);
    if (kind == CallerKind::ProviderLayered && !gLayeredLogged.exchange(true, std::memory_order_acq_rel))
    {
        try
        {
            const std::string where = Where(caller);
            RecordWrappedOwnerIfEmpty(xefg_cuda_policy::ExtractWhereModuleKey(where));
            Log("cuda_route", "\"state\":\"layered\",\"via\":\"" + where + "\"");
        }
        catch (...) {}
    }
    return kind;
}
bool ProviderCall(const void* caller) noexcept
{
    return ClassifyProviderCall(caller) != CallerKind::Other;
}

// psorefused.1 (board #543): where a pipeline state call came from. A module that hooks pipeline creation between the
// provider and the wrapper (or the runtime) is the first frame after the wrapper's: the SCSKiller shader recorder's
// d3d12.dll under ReShade (CONTROL Resonant, 16 Oct) and a dxgi.dll setup in Keeper (20 Oct) kept every layer on the
// DXIL port that way, with the provider's lists adopted (that recorder does not hook list creation). A layer pipeline is
// therefore also recognized when the provider's image is a frame of this bounded walk above that module; lists keep
// ProviderCall, so a launch still needs a list the provider created itself.
struct Origin
{
    const void* first{};  // the first frame after the wrapper's frames (the hook's caller when that is not the wrapper's)
    bool strict{};        // ProviderCall's rule: the caller, or after the wrapper's frames the first frame, is the provider's
    int provider{-1};     // frames from first up to the provider's first frame; -1: none within the walk
    USHORT frames{};      // frames walked
};
std::atomic<bool> gStackRecognition{true};
Origin OriginOf(const void* caller) noexcept
{
    Origin origin{caller};
    if (FromProvider(caller)) { origin.strict = true; origin.provider = 0; return origin; }
    std::array<void*, 32> frames{};
    origin.frames = RtlCaptureStackBackTrace(0, USHORT(frames.size()), frames.data(), nullptr);
    size_t i = 0;
    while (i < origin.frames && frames[i] != caller) ++i;      // this module's frames, up to the hook's return address
    while (i < origin.frames && FromWrapper(frames[i])) ++i;  // the wrapper's frames
    if (i >= origin.frames) return origin;                    // the hook's caller not found, or nothing above the wrapper
    origin.first = frames[i];
    origin.strict = FromWrapper(caller) && FromProvider(frames[i]);
    for (size_t j = i; j < origin.frames; ++j)
        if (FromProvider(frames[j])) { origin.provider = int(j - i); break; }
    return origin;
}
bool Accepted(const Origin& origin) noexcept
{
    return origin.strict || (origin.provider >= 0 && gStackRecognition.load(std::memory_order_relaxed));
}
std::string OriginFields(const void* caller, const Origin& origin)
{
    return "\"caller\":\"" + Where(caller) + "\",\"first\":\"" + Where(origin.first) + "\",\"provider_frame\":" +
        std::to_string(origin.provider) + ",\"frames\":" + std::to_string(origin.frames);
}

// psorefused.1: a pipeline state the route did not recognize although its program is a layer's (caller: the provider is
// not within the walk; device: another device than the route's), or the provider created it as a stream the route does
// not parse. Each reason is logged once (a stream once per subobject type, four lines at most), so a tester log names
// the module or the stream shape in the way. Logging only: recognition does not depend on it.
enum PsoRefusal : uint32_t { kPsoCaller = 1, kPsoDevice = 2, kPsoOutsideInit = 4 };
std::atomic<uint32_t> gPsoRefusals{};
std::atomic<uint64_t> gPsoStreamKinds{};
std::atomic<uint32_t> gPsoStreamLines{};
std::atomic<bool> gPsoCapacityLogged{};
// P2 (7b98268): process-wide counter for this mod's own XeFG Init / BuildPipelines windows (not thread_local,
// because libxess_fg may compile PSOs on worker threads spawned during Init).
std::atomic<bool> gSecondXeFgModule{false};
std::atomic<uint64_t> gPsoOutsideInitSkipped{0};
std::atomic<uint32_t> gPsoOutsideInitLogCount{0};

bool IsXeFgInitWindowOpen() noexcept
{
    return xefg_cuda_policy::ShouldRecognizePsoInInitWindow(xefg_cuda::gXeFgInitDepth.load(std::memory_order_acquire));
}

void LogPsoOutsideInitSkipped(const char* api, uint64_t bytes, bool layerSized, const void* caller) noexcept
{
    gPsoOutsideInitSkipped.fetch_add(1u, std::memory_order_relaxed);
    if (gPsoOutsideInitLogCount.fetch_add(1u, std::memory_order_relaxed) >= xefg_cuda_policy::kPsoOutsideInitMaxLogs)
        return;
    try
    {
        Log("cuda_pso_skipped", xefg_cuda_policy::FormatPsoOutsideInitLogFields(
            api, bytes, layerSized, gSecondXeFgModule.load(std::memory_order_acquire), Where(caller)));
    }
    catch (...) {}
}

void LayerRefused(PsoRefusal reason, const char* text, const Layer& layer, const void* caller, const Origin* known = nullptr) noexcept
{
    if (gPsoRefusals.fetch_or(reason) & reason) return;
    try
    {
        std::string extra;
        if (reason == kPsoOutsideInit)
        {
            extra = gSecondXeFgModule.load(std::memory_order_acquire)
                ? ",\"second_xefg_module\":true"
                : ",\"second_xefg_module\":false";
        }
        Log("cuda_pso_refused", std::string("\"reason\":\"") + text + "\",\"program\":\"" + layer.info.program + "\"," +
            OriginFields(caller, known ? *known : OriginOf(caller)) + extra);
    }
    catch (...) {}
}

// The open list CreateCommandList returns (recording into allocator from initial), made as
// CreateCommandList1 + Reset: its first Reset has happened before the provider records.
XEFG_CUDA_NOINLINE HRESULT HandleCreateCommandListProvider(ID3D12Device* self, UINT mask, D3D12_COMMAND_LIST_TYPE type,
    ID3D12CommandAllocator* allocator, ID3D12PipelineState* initial, REFIID iid, void** out, void* caller, CreateListFn orig)
{
    ComPtr<ID3D12Device4> device4;
    ComPtr<ID3D12GraphicsCommandList> list;
    // The original CreateCommandList1 (not our hook: the provider's list is opened below).
    CreateList1Fn create1{};
    if (SUCCEEDED(self->QueryInterface(IID_PPV_ARGS(&device4)))
        && (create1 = DeviceOriginal<CreateList1Fn>(device4.Get(), kCreateCommandList1)) != nullptr
        && SUCCEEDED(create1(device4.Get(), mask, type, D3D12_COMMAND_LIST_FLAG_NONE, IID_PPV_ARGS(&list))))
    {
        if (SUCCEEDED(list->Reset(allocator, initial)))
        {
            void* requested{};
            if (SUCCEEDED(list->QueryInterface(iid, &requested)))
            {
                PinCudaRouteModule();
                AdoptCreated(list.Get(), type, nullptr, "list", caller);
                auto& r = tRecording;
                InitRecording(r, list.Get());
                r.lastState = initial;
                Bind(r, initial);
                if (r.layer) gLayerBinds.fetch_add(1, std::memory_order_relaxed);
                *out = requested;
                return S_OK;
            }
            list->Close();
        }
    }
    return orig(self, mask, type, allocator, initial, iid, out);
}

HRESULT STDMETHODCALLTYPE HookCreateCommandList(ID3D12Device* self, UINT mask, D3D12_COMMAND_LIST_TYPE type,
    ID3D12CommandAllocator* allocator, ID3D12PipelineState* initial, REFIID iid, void** out)
{
    void* const caller = _ReturnAddress();
    const auto orig = DeviceOriginal<CreateListFn>(self, kCreateCommandList);
    if (!out || !allocator || !ProviderCall(caller) || !Routable(self, type))
        return orig(self, mask, type, allocator, initial, iid, out);
    return HandleCreateCommandListProvider(self, mask, type, allocator, initial, iid, out, caller, orig);
}

// A closed list: its first Reset (on a temporary allocator, held with the list) and Close happen here, so
// the provider's first Reset finds the table the list keeps.
XEFG_CUDA_NOINLINE HRESULT HandleCreateCommandList1Provider(ID3D12Device4* self, UINT mask, D3D12_COMMAND_LIST_TYPE type,
    D3D12_COMMAND_LIST_FLAGS flags, REFIID iid, void** out, void* caller, CreateList1Fn orig)
{
    const HRESULT result = orig(self, mask, type, flags, iid, out);
    if (SUCCEEDED(result) && out && *out)
    {
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12CommandAllocator> temporary;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&list)))
            && SUCCEEDED(self->CreateCommandAllocator(type, IID_PPV_ARGS(&temporary)))
            && SUCCEEDED(list->Reset(temporary.Get(), nullptr)) && SUCCEEDED(list->Close()))
        {
            PinCudaRouteModule();
            AdoptCreated(list.Get(), type, temporary.Get(), "list1", caller);
        }
    }
    return result;
}

HRESULT STDMETHODCALLTYPE HookCreateCommandList1(ID3D12Device4* self, UINT mask, D3D12_COMMAND_LIST_TYPE type,
    D3D12_COMMAND_LIST_FLAGS flags, REFIID iid, void** out)
{
    void* const caller = _ReturnAddress();
    const auto orig = DeviceOriginal<CreateList1Fn>(self, kCreateCommandList1);
    if (!out || !ProviderCall(caller) || !Routable(self, type))
        return orig(self, mask, type, flags, iid, out);
    return HandleCreateCommandList1Provider(self, mask, type, flags, iid, out, caller, orig);
}

// A pipeline state whose program is a layer's, on the route's device, created by the provider (OriginOf). Only a program
// of a layer's exact size is hashed (psorefused.1): every module's compute pipelines reach this, and only the provider's
// count.
void Recognize(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, REFIID iid, void* created, const void* caller) noexcept
{
    try
    {
        const SIZE_T length = desc.CS.BytecodeLength;
        if (!desc.CS.pShaderBytecode || length < 32 || length > 1000000)
            return;
        const bool knownSize = std::any_of(std::begin(kLayers), std::end(kLayers),
            [length](const Layer& layer) { return length == layer.bytes || length == layer.ownBytes; });
        bool isFlowRs = false;
        if (desc.pRootSignature)
        {
            uint8_t flowFlag = 0u;
            UINT dataSz = sizeof(flowFlag);
            if (SUCCEEDED(desc.pRootSignature->GetPrivateData(kFlowRootSigGuid, &dataSz, &flowFlag)) && flowFlag == 1u)
                isFlowRs = true;
        }
        if (!knownSize && !isFlowRs)
            return;
        sha256_util::Digest digest{};
        if (!sha256_util::Compute(desc.CS.pShaderBytecode, length, digest)) return;
        const auto hash = sha256_util::LowerHex(digest);
        for (size_t i = 0; i < std::size(kLayers); ++i)
        {
            const bool own = kLayers[i].info.ownSha256 && hash == kLayers[i].info.ownSha256;
            if (hash != kLayers[i].info.sha256 && !own) continue;
            if (!IsXeFgInitWindowOpen())
            {
                gPsoOutsideInitSkipped.fetch_add(1u, std::memory_order_relaxed);
                LayerRefused(kPsoOutsideInit, "outside_init", kLayers[i], caller);
                return;
            }
            ComPtr<IUnknown> identity;
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(&identity))) || identity.Get() != gDeviceIdentity)
            { LayerRefused(kPsoDevice, "device", kLayers[i], caller); return; }
            const Origin origin = OriginOf(caller);
            if (!Accepted(origin)) { LayerRefused(kPsoCaller, "caller", kLayers[i], caller, &origin); return; }
            ComPtr<ID3D12PipelineState> state;
            if (FAILED(static_cast<IUnknown*>(created)->QueryInterface(IID_PPV_ARGS(&state)))) return;
            if (iid != __uuidof(ID3D12PipelineState) && state.Get() != created) return; // keyed by the pointer bound later
            // Recognized above the provider's first frame: the layer's line names the module in between.
            const std::string stack = origin.strict ? std::string() : ",\"origin\":\"stack\",\"first\":\"" + Where(origin.first) +
                "\",\"provider_frame\":" + std::to_string(origin.provider);
            std::lock_guard lock(gMutex);
            if (!Insert(state.Get(), uint8_t(i + 1)))
            {
                Prune();
                if (!Insert(state.Get(), uint8_t(i + 1)))
                {
                    if (!gPsoCapacityLogged.exchange(true))
                    {
                        try { Log("cuda_pso_refused", std::string("\"reason\":\"capacity\",\"program\":\"") + kLayers[i].info.program + "\""); }
                        catch (...) {}
                    }
                    return;
                }
            }
            gHeld.push_back(state.Detach());
            gAnyLayer.store(true, std::memory_order_release);
            gLayerCount.fetch_add(1, std::memory_order_relaxed);
            gCacheEpoch.fetch_add(1, std::memory_order_release);
            if (!gLayerSeen[i].exchange(true) && gActive.load(std::memory_order_relaxed))
            {
                Log("cuda_layer", std::string("\"program\":\"") + kLayers[i].info.program + "\",\"kernel\":\"" +
                    kLayers[i].info.kernel + "\"" + (own ? ",\"source\":\"rtxmfg\"" : "") + stack);
            }
            return;
        }
        for (size_t i = 0; i < std::size(xefg_cuda_chain::kFirstLayers); ++i)
        {
            if (hash != xefg_cuda_chain::kFirstLayers[i].sha256) continue;
            ComPtr<IUnknown> identity;
            ComPtr<ID3D12PipelineState> state;
            if (!IsXeFgInitWindowOpen() || FAILED(device->QueryInterface(IID_PPV_ARGS(&identity))) || identity.Get() != gDeviceIdentity ||
                !Accepted(OriginOf(caller)) || FAILED(static_cast<IUnknown*>(created)->QueryInterface(IID_PPV_ARGS(&state))) ||
                (iid != __uuidof(ID3D12PipelineState) && state.Get() != created))
                return;
            std::lock_guard lock(gMutex);
            if (Insert(state.Get(), uint8_t(std::size(kLayers) + i + 1)))
            {
                gHeld.push_back(state.Detach());
                gAnyLayer.store(true, std::memory_order_release);
                gCacheEpoch.fetch_add(1, std::memory_order_release);
            }
            return;
        }
        if (isFlowRs && ProviderCall(caller))
        {
            bool shouldLog = false;
            {
                std::lock_guard flock(gUnknownFlowMutex);
                if (gUnknownFlowHashes.size() < 8u &&
                    std::find(gUnknownFlowHashes.begin(), gUnknownFlowHashes.end(), hash) == gUnknownFlowHashes.end())
                {
                    gUnknownFlowHashes.push_back(hash);
                    shouldLog = true;
                }
            }
            if (shouldLog)
                Log("cuda_unknown_flow_shader", "\"bytes\":" + std::to_string(length) + ",\"sha256\":\"" + hash + "\"");
        }
    }
    catch (...) {}
}

using CreateRootSigFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
XEFG_CUDA_NOINLINE HRESULT HandleCreateRootSignatureProvider(
    ID3D12Device* self, UINT nodeMask, const void* blob, SIZE_T blobBytes, REFIID iid, void** out, CreateRootSigFn orig)
{
    HRESULT result = S_OK;
    const void* usedBlob = blob;
    SIZE_T usedBytes = blobBytes;
    const bool overridden =
        xefg_wmma::TryCreateOverrideRootSignature(self, nodeMask, blob, blobBytes, iid, out, orig, &usedBlob, &usedBytes);
    if (!overridden)
        result = orig(self, nodeMask, blob, blobBytes, iid, out);
    if (SUCCEEDED(result) && usedBlob && usedBytes > 0 && out && *out)
    {
        ComPtr<ID3D12RootSignature> rs;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&rs))) && rs)
        {
            RecordPipelineRootSignature(rs.Get(), nodeMask, usedBlob, usedBytes);
            if (IsFlowLayerRootSignatureBlob(usedBlob, usedBytes))
            {
                const uint8_t flowFlag = 1u;
                rs->SetPrivateData(kFlowRootSigGuid, sizeof(flowFlag), &flowFlag);
            }
        }
    }
    return result;
}

HRESULT STDMETHODCALLTYPE HookCreateRootSignature(ID3D12Device* self, UINT nodeMask, const void* blob, SIZE_T blobBytes, REFIID iid, void** out)
{
    void* const caller = _ReturnAddress();
    const auto orig = DeviceOriginal<CreateRootSigFn>(self, kCreateRootSignature);
    if (!blob || blobBytes == 0 || !ProviderCall(caller))
        return orig(self, nodeMask, blob, blobBytes, iid, out);
    return HandleCreateRootSignatureProvider(self, nodeMask, blob, blobBytes, iid, out, orig);
}

std::atomic<uint64_t> gPsoHookCalls{0};
std::atomic<uint64_t> gPsoHookProviderStrict{0};
std::atomic<uint64_t> gPsoHookProviderLayered{0};
std::atomic<uint64_t> gPsoHookOther{0};
std::atomic<uint32_t> gPsoHookOriginProbes{0};
std::atomic<uint64_t> gPsoHookOriginProviderHits{0};
std::atomic<int32_t> gPsoHookMaxOriginFrames{-1};
std::atomic<uint32_t> gPsoHookOtherCallerCount{0};
std::mutex gPsoHookOtherCallersMutex;
std::vector<std::string> gPsoHookOtherCallers;
std::atomic<uint64_t> gPsoHookStreamCalls{0};
std::atomic<uint64_t> gPsoHookStreamCompute{0};
std::atomic<uint64_t> gPsoHookStreamProvider{0};
std::atomic<uint64_t> gPsoHookStreamRefused{0};

std::atomic<bool> gPsoStreamRouteEnabled{true};
std::once_flag gPsoStreamRouteOnce;

bool PsoStreamRouteEnabled() noexcept
{
    std::call_once(gPsoStreamRouteOnce, []() noexcept {
        char buf[64]{};
        const DWORD len = GetEnvironmentVariableA("XEFG_PSO_STREAM_ROUTE", buf, static_cast<DWORD>(sizeof(buf)));
        const std::string_view raw = (len > 0 && len < sizeof(buf)) ? std::string_view(buf, len) : std::string_view{};
        const auto parsed = xefg_cuda_policy::ParsePsoStreamRouteEnabled(raw);
        gPsoStreamRouteEnabled.store(parsed.enabled, std::memory_order_release);
        if (!parsed.valid)
        {
            try
            {
                Log("pso_stream_route", "\"invalid_env\":\"" + xefg_cuda_policy::SanitizeJsonStringValue(raw) + "\",\"fallback\":\"on\"");
            }
            catch (...) {}
        }
    });
    return gPsoStreamRouteEnabled.load(std::memory_order_acquire);
}

// Bidirectional re-entrancy guard across CreateComputePipelineState and CreatePipelineState.
thread_local bool tInPsoHook = false;
struct ScopedPsoHookGuard
{
    ScopedPsoHookGuard() noexcept { tInPsoHook = true; }
    ~ScopedPsoHookGuard() noexcept { tInPsoHook = false; }
    ScopedPsoHookGuard(const ScopedPsoHookGuard&) = delete;
    ScopedPsoHookGuard& operator=(const ScopedPsoHookGuard&) = delete;
};

void RecordPsoHookOther(const void* caller) noexcept
{
    if (gPsoHookOtherCallerCount.load(std::memory_order_relaxed) < xefg_cuda_policy::kPsoHookMaxOtherCallers)
    {
        try
        {
            const std::string where = Where(caller);
            std::lock_guard lock(gPsoHookOtherCallersMutex);
            if (xefg_cuda_policy::AppendDistinctOtherCaller(gPsoHookOtherCallers, where))
                gPsoHookOtherCallerCount.store(static_cast<uint32_t>(gPsoHookOtherCallers.size()), std::memory_order_relaxed);
        }
        catch (...) {}
    }
    if (gPsoHookOriginProbes.load(std::memory_order_relaxed) < xefg_cuda_policy::kPsoHookMaxOriginProbes &&
        gPsoHookOriginProbes.fetch_add(1u, std::memory_order_relaxed) < xefg_cuda_policy::kPsoHookMaxOriginProbes)
    {
        const Origin origin = OriginOf(caller);
        if (origin.provider >= 0)
        {
            gPsoHookOriginProviderHits.fetch_add(1u, std::memory_order_relaxed);
            int32_t cur = gPsoHookMaxOriginFrames.load(std::memory_order_relaxed);
            while (origin.provider > cur &&
                   !gPsoHookMaxOriginFrames.compare_exchange_weak(cur, origin.provider, std::memory_order_relaxed))
            {}
        }
    }
}

std::mutex gPsoRoleMutex;
std::set<std::string> gPsoRoleLogged;

const char* LayerFamilyName(Family family) noexcept
{
    switch (family)
    {
    case Family::Pool:    return "pool";
    case Family::Decoder: return "decoder";
    case Family::Flow:    return "flow";
    default:              return "";
    }
}

std::mutex gPsoDumpMutex;
std::set<uint64_t> gPsoDumpedFnvs;

const xefg_cuda_policy::DumpPsoBytesConfig& GetDumpPsoBytesConfig() noexcept
{
    static const xefg_cuda_policy::DumpPsoBytesConfig cfg = []() noexcept {
        char buf[256]{};
        const DWORD len = GetEnvironmentVariableA("XEFG_DUMP_PSO_BYTES", buf, static_cast<DWORD>(sizeof(buf)));
        if (len == 0 || len >= sizeof(buf))
            return xefg_cuda_policy::DumpPsoBytesConfig{};
        return xefg_cuda_policy::ParseDumpPsoBytesEnv(std::string_view(buf, len));
    }();
    return cfg;
}

void DumpProviderPsoIfRequested(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
{
    if (!desc || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0)
        return;
    const auto& cfg = GetDumpPsoBytesConfig();
    if (cfg.count == 0u || !cfg.Contains(desc->CS.BytecodeLength))
        return;
    try
    {
        const uint32_t byteSize = static_cast<uint32_t>(desc->CS.BytecodeLength);
        const uint64_t fnv = xefg_cuda_policy::ComputeShaderFnv1a64(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        {
            std::lock_guard lock(gPsoDumpMutex);
            if (gPsoDumpedFnvs.size() >= xefg_cuda_policy::kMaxDumpPsoFiles || !gPsoDumpedFnvs.insert(fnv).second)
                return;
        }
        HMODULE selfMod = nullptr;
        if (!GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&DumpProviderPsoIfRequested), &selfMod) || !selfMod)
            return;
        wchar_t modPath[MAX_PATH]{};
        const DWORD len = GetModuleFileNameW(selfMod, modPath, MAX_PATH);
        if (len == 0 || len >= MAX_PATH)
            return;
        const std::string filename = xefg_cuda_policy::FormatPsoDumpFilename(byteSize, fnv);
        const std::filesystem::path outPath = std::filesystem::path(modPath).parent_path() / filename;
        std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(static_cast<const char*>(desc->CS.pShaderBytecode), static_cast<std::streamsize>(desc->CS.BytecodeLength));
        out.flush();
        if (!out.good())
            return;
        Log("pso_dump", xefg_cuda_policy::FormatPsoDumpLogJson(byteSize, fnv, filename));
    }
    catch (...)
    {
    }
}

// v17r116b (X0): log-only mapping from AbPolicy pass name to ShaderPort key/family/source via bytecode FNV lookup.
void LogProviderPsoRoleOnce(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
{
    if (!desc || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0)
        return;
    try
    {
        const char* preferredName = nullptr;
        const char* layerName = nullptr;
        const char* layerFamily = nullptr;
        const auto flowKind = FallbackFlowScale::ClassifyShader(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        if (flowKind == FallbackFlowScale::ShaderKind::CoarseIn)
            preferredName = "CoarseIn";
        else if (flowKind == FallbackFlowScale::ShaderKind::RefineIn)
            preferredName = "RefineIn";
        else if (flowKind == FallbackFlowScale::ShaderKind::FlowUp)
            preferredName = "FlowUp";
        else
        {
            const bool knownSize = std::any_of(std::begin(kLayers), std::end(kLayers),
                [n = desc->CS.BytecodeLength](const Layer& l) { return n == l.bytes || (l.ownBytes && n == l.ownBytes); });
            if (knownSize)
            {
                sha256_util::Digest digest{};
                if (sha256_util::Compute(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, digest))
                {
                    const std::string hash = sha256_util::LowerHex(digest);
                    for (const auto& layer : kLayers)
                    {
                        if (hash == layer.info.sha256 || (layer.info.ownSha256 && hash == layer.info.ownSha256))
                        {
                            preferredName = layer.info.program;
                            layerName = layer.info.program;
                            layerFamily = LayerFamilyName(layer.family);
                            break;
                        }
                    }
                }
            }
        }

        const uint32_t byteSize = static_cast<uint32_t>(desc->CS.BytecodeLength);
        const uint64_t fnv = xefg_cuda_policy::ComputeShaderFnv1a64(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        const std::string passName = xefg_cuda_policy::FormatComputePassName(fnv, byteSize, preferredName);

        {
            std::lock_guard lock(gPsoRoleMutex);
            if (gPsoRoleLogged.size() >= 256u || !gPsoRoleLogged.insert(passName).second)
                return;
        }

        xefg_cuda_policy::ShaderPortBytecodeKey foundKey{};
        const bool matched = xefg_cuda_policy::GlobalShaderPortKeyMap().Lookup(fnv, foundKey);

        xefg_cuda_policy::PsoRoleLogFields fields{};
        fields.pass = passName;
        fields.key = matched ? foundKey.key : std::string{};
        fields.family = matched ? xefg_cuda_policy::ParseShaderPortKeyFamily(foundKey.key) : -1;
        fields.source = matched ? foundKey.source : xefg_cuda_policy::ShaderPortKeySource::None;
        fields.matched = matched;
        fields.bytes = byteSize;
        if (layerName && layerName[0] != '\0')
            fields.layer = layerName;
        if (layerFamily && layerFamily[0] != '\0')
            fields.layerFamily = layerFamily;
        Log("pso_role", xefg_cuda_policy::FormatPsoRoleLogJson(fields));
    }
    catch (...)
    {
    }
}

// ---- W1b + W16: Delta-FG HLSL rewritten warp shaders (8 variants: M18 + M16) on D3D12 / vkd3d-proton ---------
struct DeltaWarpD3d12DeviceState
{
    bool evaluated7423 = false;
    bool allowOverride7423 = false;
    bool active7423 = false;
    bool vkd3d = false;
    std::string reason7423;

    // W16 per-device hardware & latch snapshot for variants 1..7
    bool hwQueried = false;
    bool isXvk = false;
    uint32_t vendorId = 0u;
    uint32_t deviceId = 0u;
    bool smOk = false;
    uint32_t highestSm = 0u;
    bool waveOk = false;
    uint32_t waveMin = 0u;
    uint32_t waveMax = 0u;
    std::array<bool, 8> variantEvaluated{};
    std::array<bool, 8> variantAllowed{};
    std::array<bool, 8> variantActive{};
};

struct DeltaWarpD3d12VariantBlob
{
    bool loaded = false;
    std::vector<uint8_t> bytecode;
};

struct DeltaWarpD3d12ProgramCache
{
    bool attempted = false;
    bool warpVerified = false;
    std::array<DeltaWarpD3d12VariantBlob, 8> variants{};
};

std::mutex gDeltaWarpD3d12Mutex;
std::atomic<bool> gDeltaWarpIniEnabled{true};
std::atomic<bool> gDeltaWarpAllIniEnabled{false};
std::atomic<bool> gDeltaWarpXmxPort{false};
std::wstring gDeltaWarpProgramsDir;
DeltaWarpD3d12ProgramCache gDeltaWarpProgram;
std::vector<std::pair<ID3D12Device*, DeltaWarpD3d12DeviceState>> gDeltaWarpDevices;
DeltaWarpD3d12Status gDeltaWarpLastStatus{};

// Crash latch of the W16 warps, on native D3D12 and on the WMMA bridge. The file is there while XeFG builds a pipeline with one
// of them and during its first evaluations, not in between: a player who never turns frame generation on leaves nothing behind.
struct DeltaWarpAllLatch
{
    std::mutex mutex;
    xefg_crash_latch::CrashLatchSession session{};
    bool begun = false;
    bool armed = false;    // the file is on disk
    bool done = false;     // enough evaluations ran
    uint64_t executes = 0u;
};
DeltaWarpAllLatch gWarpAllLatch;
std::atomic<bool> gWarpAllReady{false}; // one of the warps is in use and the latch hasn't seen enough evaluations

// {39da4e09-bd1c-4198-9fae-86bbe3be41fd} (ID3D12DXVKInteropDevice from vkd3d-proton)
constexpr GUID kIidId3d12DxvkInteropDevice =
    { 0x39da4e09u, 0xbd1cu, 0x4198u, { 0x9fu, 0xaeu, 0x86u, 0xbbu, 0xe3u, 0xbeu, 0x41u, 0xfdu } };

std::filesystem::path DeltaWarpD3d12CrashLatchPath() noexcept
{
    try
    {
        wchar_t localAppData[MAX_PATH]{};
        const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
        if (len == 0 || len >= MAX_PATH)
            return {};
        std::filesystem::path dir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        return dir / VulkanPolicy::kDeltaWarpD3d12CrashLatchFile;
    }
    catch (...)
    {
        return {};
    }
}

void WriteDeltaWarpD3d12CrashLatch(const xefg_cuda_policy::CrashLatchRecord& rec) noexcept
{
    try
    {
        const auto path = DeltaWarpD3d12CrashLatchPath();
        if (path.empty())
            return;
        std::ofstream out(path, std::ios::trunc);
        if (out.is_open())
        {
            const std::string body = xefg_cuda_policy::FormatCrashLatchRecord(rec);
            out.write(body.data(), static_cast<std::streamsize>(body.size()));
            out.flush();
        }
    }
    catch (...) {}
}

void DeleteWarpAllLatchFile() noexcept
{
    try
    {
        const auto path = DeltaWarpD3d12CrashLatchPath();
        if (!path.empty())
            DeleteFileW(path.c_str());
    }
    catch (...) {}
}

// With gWarpAllLatch.mutex held. True when this call wrote the file
bool ArmWarpAllLatchLocked() noexcept
{
    auto& l = gWarpAllLatch;
    if (l.armed || !l.begun || !l.session.record.key.Valid())
        return false;
    WriteDeltaWarpD3d12CrashLatch(l.session.Arm());
    l.armed = true;
    return true;
}

bool ReadFileBytesBounded(const std::filesystem::path& path, size_t maxBytes, std::vector<uint8_t>& out) noexcept
{
    try
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto pos = f.tellg();
        if (pos <= 0 || static_cast<uint64_t>(pos) > maxBytes) return false;
        out.resize(static_cast<size_t>(pos));
        f.seekg(0, std::ios::beg);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), pos));
    }
    catch (...)
    {
        return false;
    }
}

void EnsureDeltaWarpD3d12ProgramLoadedLocked() noexcept
{
    if (gDeltaWarpProgram.attempted)
        return;
    gDeltaWarpProgram.attempted = true;
    try
    {
        std::filesystem::path baseDir(gDeltaWarpProgramsDir);
        if (baseDir.empty())
            return;
        std::filesystem::path deltaDir = baseDir / L"delta_fg";
        std::vector<uint8_t> manifestBytes;
        if (!ReadFileBytesBounded(deltaDir / L"manifest.json", VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes))
        {
            deltaDir = baseDir / L"vulkan" / L"delta_fg";
            if (!ReadFileBytesBounded(deltaDir / L"manifest.json", VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes))
                return;
        }
        VulkanPolicy::DeltaWarpManifest manifest{};
        if (!VulkanPolicy::ParseDeltaWarpManifestJson(
                std::string_view(reinterpret_cast<const char*>(manifestBytes.data()), manifestBytes.size()),
                manifest))
            return;

        gDeltaWarpProgram.warpVerified = manifest.d3d12WarpVerified;
        for (size_t i = 0; i < VulkanPolicy::kDeltaWarpVariants.size(); ++i)
        {
            const auto& entry = manifest.variants[i];
            if (!entry.dxilValid)
                continue;
            std::vector<uint8_t> dxilBytes;
            if (!ReadFileBytesBounded(deltaDir / entry.dxilFile, 2u * 1024u * 1024u, dxilBytes))
                continue;
            if (dxilBytes.size() != entry.dxilBytes)
                continue;
            sha256_util::Digest digest{};
            if (!sha256_util::Compute(dxilBytes.data(), dxilBytes.size(), digest))
                continue;
            if (sha256_util::LowerHex(digest) != entry.dxilOverrideSha256)
                continue;
            if (!VulkanPolicy::ValidateDeltaWarpDxilContainer(dxilBytes.data(), dxilBytes.size(), nullptr, entry.model))
                continue;
            gDeltaWarpProgram.variants[i].bytecode = std::move(dxilBytes);
            gDeltaWarpProgram.variants[i].loaded = true;
        }
    }
    catch (...)
    {
    }
}

void QueryAdapterVendorAndDeviceId(ID3D12Device* device, uint32_t& outVendorId, uint32_t& outDeviceId) noexcept
{
    outVendorId = 0u;
    outDeviceId = 0u;
    if (!device) return;
    const LUID luid = device->GetAdapterLuid();
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory)
        return;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter)
    {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)))
        {
            outVendorId = desc.VendorId;
            outDeviceId = desc.DeviceId;
        }
    }
}

bool IsVkd3dProtonDevice(ID3D12Device* device) noexcept
{
    if (!device) return false;
    ComPtr<IUnknown> interop;
    return SUCCEEDED(device->QueryInterface(kIidId3d12DxvkInteropDevice, reinterpret_cast<void**>(interop.GetAddressOf()))) && interop;
}

void LogDeltaWarpVariantD3d12(const VulkanPolicy::DeltaWarpVariantInfo& info, bool on, const char* reason) noexcept
{
    try
    {
        char buf[256]{};
        std::snprintf(buf, sizeof(buf),
            "\"api\":\"d3d12\",\"program\":%u,\"model\":%u,\"packed\":%u,\"state\":\"%s\",\"reason\":\"%s\"",
            info.program, static_cast<unsigned>(info.model), info.packed ? 1u : 0u,
            on ? "on" : "off", reason ? reason : "unknown");
        Log("delta_warp_variant", buf);
    }
    catch (...) {}
}

bool TryEvaluateDeltaWarpD3d12VariantForDevice(
    ID3D12Device* device,
    int variantIdx,
    std::span<const uint8_t>& outBytecode) noexcept
{
    outBytecode = {};
    if (!device || variantIdx < 0 || variantIdx >= static_cast<int>(VulkanPolicy::kDeltaWarpVariants.size()))
        return false;
    const size_t idx = static_cast<size_t>(variantIdx);
    const auto& varInfo = VulkanPolicy::kDeltaWarpVariants[idx];

    bool needHwQuery = false;
    {
        std::lock_guard lock(gDeltaWarpD3d12Mutex);
        for (auto& kv : gDeltaWarpDevices)
        {
            if (kv.first == device)
            {
                if (kv.second.variantEvaluated[idx])
                {
                    if (kv.second.variantAllowed[idx] && gDeltaWarpProgram.variants[idx].loaded)
                    {
                        outBytecode = gDeltaWarpProgram.variants[idx].bytecode;
                        return true;
                    }
                    return false;
                }
                needHwQuery = !kv.second.hwQueried;
                break;
            }
        }
        if (!needHwQuery)
        {
            bool found = false;
            for (auto& kv : gDeltaWarpDevices)
                if (kv.first == device) { found = true; break; }
            if (!found) needHwQuery = true;
        }
    }

    // Device queries run without our mutex held.
    bool isXvk = false, isVkd3d = false, smOk = false, waveOk = false;
    uint32_t vendorId = 0u, deviceId = 0u, highestSm = 0u, waveMin = 0u, waveMax = 0u;
    if (needHwQuery)
    {
        isXvk = VulkanRuntime::IsXvkDevice(device);
        isVkd3d = IsVkd3dProtonDevice(device);
        QueryAdapterVendorAndDeviceId(device, vendorId, deviceId);

        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_4 };
        smOk = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)));
        highestSm = smOk ? static_cast<uint32_t>(sm.HighestShaderModel) : 0u;

        D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
        waveOk = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)));
        waveMin = waveOk ? opt1.WaveLaneCountMin : 0u;
        waveMax = waveOk ? opt1.WaveLaneCountMax : 0u;

    }

    char envBuf[32]{};
    const char* envName = (idx == 0u) ? "XEFG_DELTA_WARP" : "XEFG_DELTA_WARP_ALL";
    const DWORD envLen = GetEnvironmentVariableA(envName, envBuf, static_cast<DWORD>(sizeof(envBuf)));
    const char* envPtr = (envLen > 0 && envLen < sizeof(envBuf)) ? envBuf : nullptr;
    const bool asked = gDeltaWarpIniEnabled.load(std::memory_order_acquire), softwareTest = xefg_warp_times::IsTest(device);
    const bool sameImage = VulkanPolicy::DeltaWarpGivesTheSameImage(varInfo);
    char firstBuf[32]{};
    const DWORD firstLen = GetEnvironmentVariableA("XEFG_DELTA_WARP", firstBuf, static_cast<DWORD>(sizeof(firstBuf)));
    const bool firstAsked = VulkanPolicy::DeltaWarpD3d12Asked(asked, firstLen > 0 && firstLen < sizeof(firstBuf) ? firstBuf : nullptr);
    const bool crashLatched = idx != 0u && (DeltaWarpAllRequested() || (sameImage && firstAsked)) && BeginDeltaWarpAllLatch(device);

    std::lock_guard lock(gDeltaWarpD3d12Mutex);
    EnsureDeltaWarpD3d12ProgramLoadedLocked();

    DeltaWarpD3d12DeviceState* stPtr = nullptr;
    for (auto& kv : gDeltaWarpDevices)
    {
        if (kv.first == device)
        {
            stPtr = &kv.second;
            break;
        }
    }
    if (!stPtr)
    {
        gDeltaWarpDevices.emplace_back(device, DeltaWarpD3d12DeviceState{});
        stPtr = &gDeltaWarpDevices.back().second;
    }
    if (!stPtr->hwQueried && needHwQuery)
    {
        stPtr->hwQueried = true;
        stPtr->isXvk = isXvk;
        stPtr->vkd3d = isVkd3d;
        stPtr->vendorId = vendorId;
        stPtr->deviceId = deviceId;
        stPtr->smOk = smOk;
        stPtr->highestSm = highestSm;
        stPtr->waveOk = waveOk;
        stPtr->waveMin = waveMin;
        stPtr->waveMax = waveMax;
    }

    if (stPtr->variantEvaluated[idx])
    {
        if (stPtr->variantAllowed[idx] && gDeltaWarpProgram.variants[idx].loaded)
        {
            outBytecode = gDeltaWarpProgram.variants[idx].bytecode;
            return true;
        }
        return false;
    }

    const bool progLoaded = gDeltaWarpProgram.variants[idx].loaded;
    VulkanPolicy::DeltaWarpGateDecision decision{};
    if (idx == 0u)
    {
        VulkanPolicy::DeltaWarpD3d12GateInput in{};
        in.vendorId = stPtr->vendorId;
        in.shaderModelQueryOk = stPtr->smOk;
        in.highestShaderModel = stPtr->highestSm;
        in.waveQueryOk = stPtr->waveOk;
        in.waveLaneCountMin = stPtr->waveMin;
        in.waveLaneCountMax = stPtr->waveMax;
        in.isXvkDevice = stPtr->isXvk;
        in.isXmxPort = gDeltaWarpXmxPort.load(std::memory_order_acquire);
        in.programLoaded = progLoaded;
        in.warpVerified = gDeltaWarpProgram.warpVerified;
        in.iniEnabled = asked;
        in.softwareTest = softwareTest;
        in.envOverride = envPtr;
        decision = VulkanPolicy::ResolveDeltaWarpD3d12Gate(in);

        stPtr->evaluated7423 = true;
        stPtr->allowOverride7423 = decision.enabled && progLoaded;
        stPtr->reason7423 = decision.reason;
        gDeltaWarpLastStatus.evaluated = true;
        gDeltaWarpLastStatus.active = stPtr->allowOverride7423;
        gDeltaWarpLastStatus.reason = stPtr->reason7423;

        try
        {
            Log("delta_warp_d3d12",
                std::string("\"state\":\"") + (stPtr->allowOverride7423 ? "on" : "off") +
                "\",\"reason\":\"" + stPtr->reason7423 +
                "\",\"api\":\"d3d12\",\"vkd3d\":" + (stPtr->vkd3d ? "1" : "0"));
        }
        catch (...) {}
    }
    else
    {
        VulkanPolicy::DeltaWarpD3d12AllGateInput in{};
        in.vendorId = stPtr->vendorId;
        in.shaderModelQueryOk = stPtr->smOk;
        in.highestShaderModel = stPtr->highestSm;
        in.waveQueryOk = stPtr->waveOk;
        in.waveLaneCountMin = stPtr->waveMin;
        in.waveLaneCountMax = stPtr->waveMax;
        in.isXvkDevice = stPtr->isXvk;
        in.isXmxPort = gDeltaWarpXmxPort.load(std::memory_order_acquire);
        in.crashLatched = crashLatched;
        in.programLoaded = progLoaded;
        in.iniEnabled = gDeltaWarpAllIniEnabled.load(std::memory_order_acquire);
        in.softwareTest = softwareTest;
        in.envOverride = envPtr;
        in.sameImage = sameImage;
        in.firstAsked = firstAsked;
        decision = VulkanPolicy::ResolveDeltaWarpD3d12AllGate(in);
    }

    stPtr->variantEvaluated[idx] = true;
    stPtr->variantAllowed[idx] = decision.enabled && progLoaded;
    LogDeltaWarpVariantD3d12(varInfo, stPtr->variantAllowed[idx], decision.reason);

    if (stPtr->variantAllowed[idx])
    {
        outBytecode = gDeltaWarpProgram.variants[idx].bytecode;
        return true;
    }
    return false;
}

int MatchDeltaWarpVariant(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
{
    if (!desc || !desc->CS.pShaderBytecode)
        return -1;
    const SIZE_T len = desc->CS.BytecodeLength;
    if (len == VulkanPolicy::kDeltaWarpDxilBytes)
    {
        if (xefg_cuda_policy::ComputeShaderFnv1a64(desc->CS.pShaderBytecode, len) != VulkanPolicy::kDeltaWarpDxilFnv1a64)
            return -1;
        sha256_util::Digest digest{};
        if (!sha256_util::Compute(desc->CS.pShaderBytecode, len, digest))
            return -1;
        return (sha256_util::LowerHex(digest) == VulkanPolicy::kDeltaWarpDxilSha256) ? 0 : -1;
    }
    if (len < 36000u || len > 56000u)
        return -1;
    sha256_util::Digest digest{};
    if (!sha256_util::Compute(desc->CS.pShaderBytecode, len, digest))
        return -1;
    return VulkanPolicy::FindDeltaWarpVariantIndexBySha256(sha256_util::LowerHex(digest));
}

bool IsTargetDeltaWarpDxil4d0dee8a(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
{
    return MatchDeltaWarpVariant(desc) == 0;
}

HRESULT HandleComputePipelineStateCreation(
    ID3D12Device* self,
    const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
    REFIID iid,
    void** out,
    void* caller,
    bool providerCaller,
    CreateComputeFn orig)
{
    const HRESULT result = providerCaller
        ? gBlobCache.CreateCompute(desc, iid, out,
            [&](const D3D12_COMPUTE_PIPELINE_STATE_DESC* d, void** o) { return orig(self, d, iid, o); })
        : orig(self, desc, iid, out);
    if (SUCCEEDED(result) && desc && out && *out)
    {
        if (gState.load(std::memory_order_acquire) == State::Active)
            Recognize(self, *desc, iid, *out, caller);
        if (providerCaller)
        {
            LogProviderPsoRoleOnce(desc);
            DumpProviderPsoIfRequested(desc);
            xefg_wmma::OnCreateProviderComputePsoForDump(desc, iid, *out);
            if (xefg_wmma::Enabled() && xefg_wmma::UsesD3D12Dot4Override())
                xefg_wmma::OnCreateComputePipelineState(self, desc, iid, *out, orig);
            xefg_wmma::OnCreateFallbackFlowPipelineState(self, desc, iid, *out, orig);
            if (!xefg_dp4a_port::IsCreatingKernel())
            {
                ComPtr<ID3D12PipelineState> dp4aPso;
                if (iid == __uuidof(ID3D12PipelineState))
                    dp4aPso = static_cast<ID3D12PipelineState*>(*out);
                else
                    (void)static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&dp4aPso));
                if (dp4aPso)
                {
                    xefg_dp4a_port::OnPipeline(dp4aPso.Get(), desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
                    xefg_optical_d3d12::TagProviderComputePso(dp4aPso.Get(), desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
                    XmxPasses::OnPipeline(dp4aPso.Get(), desc->pRootSignature, desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
                }
            }
        }
    }
    return result;
}

XEFG_CUDA_NOINLINE HRESULT HandleCreateComputePipelineStateProvider(
    ID3D12Device* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void** out,
    void* caller, CallerKind callerKind, CreateComputeFn orig)
{
    ScopedPsoHookGuard guard;
    if (callerKind == CallerKind::ProviderStrict)
        gPsoHookProviderStrict.fetch_add(1u, std::memory_order_relaxed);
    else
        gPsoHookProviderLayered.fetch_add(1u, std::memory_order_relaxed);
    if (!IsXeFgInitWindowOpen())
    {
        const SIZE_T bytes = (desc && desc->CS.pShaderBytecode) ? desc->CS.BytecodeLength : 0u;
        const bool layerSized = std::any_of(std::begin(kLayers), std::end(kLayers),
            [bytes](const Layer& layer) { return bytes != 0u && (bytes == layer.bytes || bytes == layer.ownBytes); });
        LogPsoOutsideInitSkipped("compute", static_cast<uint64_t>(bytes), layerSized, caller);
        return orig(self, desc, iid, out);
    }
    if (const int warpVarIdx = MatchDeltaWarpVariant(desc); warpVarIdx >= 0)
    {
        std::span<const uint8_t> overrideDxil;
        if (TryEvaluateDeltaWarpD3d12VariantForDevice(self, warpVarIdx, overrideDxil))
        {
            const auto& varInfo = VulkanPolicy::kDeltaWarpVariants[static_cast<size_t>(warpVarIdx)];
            const bool latchArmedHere = warpVarIdx > 0 && ArmDeltaWarpAllLatch();

            D3D12_COMPUTE_PIPELINE_STATE_DESC modified = *desc;
            modified.CS.pShaderBytecode = overrideDxil.data();
            modified.CS.BytecodeLength = overrideDxil.size();
            modified.CachedPSO = {};
            const HRESULT hr = orig(self, &modified, iid, out);
            if (warpVarIdx > 0)
                EndDeltaWarpAllLatchBuild(latchArmedHere, SUCCEEDED(hr));
            if (SUCCEEDED(hr) && out && *out)
            {
                {
                    std::lock_guard lock(gDeltaWarpD3d12Mutex);
                    for (auto& kv : gDeltaWarpDevices)
                    {
                        if (kv.first == self)
                        {
                            kv.second.variantActive[static_cast<size_t>(warpVarIdx)] = true;
                            if (warpVarIdx == 0) kv.second.active7423 = true;
                            break;
                        }
                    }
                    if (warpVarIdx == 0)
                    {
                        gDeltaWarpLastStatus.evaluated = true;
                        gDeltaWarpLastStatus.active = true;
                    }
                }
                ComPtr<ID3D12PipelineState> warpPso;
                if (iid == __uuidof(ID3D12PipelineState))
                    warpPso = static_cast<ID3D12PipelineState*>(*out);
                else
                    (void)static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&warpPso));
                if (warpPso)
                {
                    const uint64_t fnv = xefg_cuda_policy::ComputeShaderFnv1a64(overrideDxil.data(), overrideDxil.size());
                    xefg_wmma::TagPassName(
                        warpPso.Get(), fnv, static_cast<uint32_t>(overrideDxil.size()),
                        varInfo.model == 16u ? "warp16_rewritten" : "warp18_rewritten");
                    // By XeFG's program, so that OpticalCompose names a warp that it can't use even when it is rewritten
                    xefg_optical_d3d12::TagProviderComputePso(warpPso.Get(), desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
                    // XeFG's own beside it, for the graphics card's clock to say which one stays. Without it the rewritten one does
                    ComPtr<ID3D12PipelineState> xefgs;
                    if (SUCCEEDED(orig(self, desc, IID_PPV_ARGS(&xefgs))) && xefgs)
                    {
                        const uint64_t own = xefg_cuda_policy::ComputeShaderFnv1a64(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
                        xefg_wmma::TagPassName(xefgs.Get(), own, static_cast<uint32_t>(desc->CS.BytecodeLength), varInfo.model == 16u ? "warp16" : "warp18");
                        xefg_warp_times::Add(warpPso.Get(), xefgs.Get(), varInfo.program);
                        if (WarpConstantWeightsRequested())
                            xefg_warp_times::AddConstant(self, warpPso.Get(), modified, varInfo.program,
                                DeviceOriginal<CreateRootSigFn>(self, kCreateRootSignature), orig);
                    }
                }
                LogProviderPsoRoleOnce(desc);
                DumpProviderPsoIfRequested(desc);
                return hr;
            }
            {
                std::lock_guard lock(gDeltaWarpD3d12Mutex);
                for (auto& kv : gDeltaWarpDevices)
                {
                    if (kv.first == self)
                    {
                        kv.second.variantAllowed[static_cast<size_t>(warpVarIdx)] = false;
                        kv.second.variantActive[static_cast<size_t>(warpVarIdx)] = false;
                        if (warpVarIdx == 0)
                        {
                            kv.second.allowOverride7423 = false;
                            kv.second.active7423 = false;
                            kv.second.reason7423 = "pipeline_failed";
                        }
                    }
                }
                if (warpVarIdx == 0)
                {
                    gDeltaWarpLastStatus.evaluated = true;
                    gDeltaWarpLastStatus.active = false;
                    gDeltaWarpLastStatus.reason = "pipeline_failed";
                }
            }
            LogDeltaWarpVariantD3d12(varInfo, false, "pipeline_failed");
            if (warpVarIdx == 0)
            {
                try
                {
                    char hrHex[16]{};
                    std::snprintf(hrHex, sizeof(hrHex), "0x%08X", static_cast<unsigned>(hr));
                    Log("delta_warp_d3d12", std::string("\"state\":\"off\",\"reason\":\"pipeline_failed\",\"hr\":\"") + hrHex + "\"");
                }
                catch (...) {}
            }
        }
    }
    return HandleComputePipelineStateCreation(self, desc, iid, out, caller, /*providerCaller=*/true, orig);
}

// A pipeline of a layer's exact program size from a caller the stack walk did not place under the provider: still
// created through the original, then handed to Recognize so its psorefused line names the module in between
// (board #543). The game's own pipelines never have these sizes, so they keep the plain tail call.
bool IsLayerSizedProgram(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
{
    if (!desc || !desc->CS.pShaderBytecode)
        return false;
    const SIZE_T length = desc->CS.BytecodeLength;
    return std::any_of(std::begin(kLayers), std::end(kLayers),
        [length](const Layer& layer) { return length == layer.bytes || length == layer.ownBytes; });
}

XEFG_CUDA_NOINLINE HRESULT HandleCreateComputePipelineStateOtherLayerSized(
    ID3D12Device* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void** out,
    void* caller, CreateComputeFn orig)
{
    ScopedPsoHookGuard guard;
    return HandleComputePipelineStateCreation(self, desc, iid, out, caller, /*providerCaller=*/false, orig);
}

HRESULT STDMETHODCALLTYPE HookCreateComputePipelineState(ID3D12Device* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void** out)
{
    const auto orig = DeviceOriginal<CreateComputeFn>(self, kCreateComputePipelineState);
    if (tInPsoHook || xefg_optical_d3d12::IsInternalPsoCreation())
        return orig(self, desc, iid, out);

    void* const caller = _ReturnAddress();
    gPsoHookCalls.fetch_add(1u, std::memory_order_relaxed);
    const CallerKind callerKind = desc ? ClassifyProviderCall(caller) : CallerKind::Other;
    if (callerKind == CallerKind::Other)
    {
        gPsoHookOther.fetch_add(1u, std::memory_order_relaxed);
        if (desc)
            RecordPsoHookOther(caller);
        if (gState.load(std::memory_order_acquire) == State::Active && IsLayerSizedProgram(desc))
            return HandleCreateComputePipelineStateOtherLayerSized(self, desc, iid, out, caller, orig);
        return orig(self, desc, iid, out);
    }
    return HandleCreateComputePipelineStateProvider(self, desc, iid, out, caller, callerKind, orig);
}

// ---- pipeline state streams (ID3D12Device2::CreatePipelineState) ---------------------------------------------
// A wrapper whose add-ons may change pipelines creates them all as streams (ReShade with RenoDX loaded): the
// provider's CreateComputePipelineState reaches the runtime here. Each subobject is its type followed by its
// inner structure at that structure's alignment, padded to pointer size (d3dx12.h
// CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT).
template <class Inner> constexpr size_t InnerOffset() { return (sizeof(UINT) + alignof(Inner) - 1)/alignof(Inner)*alignof(Inner); }
template <class Inner> constexpr size_t SubobjectSize()
{
    constexpr size_t align = (std::max)(alignof(Inner), alignof(void*));
    return (InnerOffset<Inner>() + sizeof(Inner) + align - 1)/align*align;
}
// Where a stream's parse ended without a compute shader (psorefused.1 log).
struct StreamStop { const char* reason{}; UINT type{}; size_t offset{}; };
// Reconstructs a D3D12_COMPUTE_PIPELINE_STATE_DESC from a compute-only pipeline state stream.
// Returns false for any non-compute shader, unknown/duplicate subobject, misalignment, or truncation.
bool StreamComputeDesc(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, D3D12_COMPUTE_PIPELINE_STATE_DESC& out, StreamStop& stop) noexcept
{
    out = {};
    const auto* stream = static_cast<const unsigned char*>(desc.pPipelineStateSubobjectStream);
    if (!stream || reinterpret_cast<uintptr_t>(stream) % alignof(void*))
    {
        stop.reason = "stream_alignment";
        return false;
    }
    bool hasCs = false;
    uint32_t seenMask = 0u;
    size_t at = 0;
    while (at + sizeof(UINT) <= desc.SizeInBytes)
    {
        UINT type = 0;
        std::memcpy(&type, stream + at, sizeof(type));
        size_t size = 0;
        uint32_t seenBit = 0u;
        switch (type)
        {
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
            size = SubobjectSize<D3D12_SHADER_BYTECODE>();
            seenBit = 1u << 0;
            if (at + size > desc.SizeInBytes) { stop = {"stream_truncated", type, at}; return false; }
            if (seenMask & seenBit) { stop = {"stream_subobject", type, at}; return false; }
            std::memcpy(&out.CS, stream + at + InnerOffset<D3D12_SHADER_BYTECODE>(), sizeof(out.CS));
            hasCs = true;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE:
            size = SubobjectSize<ID3D12RootSignature*>();
            seenBit = 1u << 1;
            if (at + size > desc.SizeInBytes) { stop = {"stream_truncated", type, at}; return false; }
            if (seenMask & seenBit) { stop = {"stream_subobject", type, at}; return false; }
            std::memcpy(&out.pRootSignature, stream + at + InnerOffset<ID3D12RootSignature*>(), sizeof(out.pRootSignature));
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:
            size = SubobjectSize<UINT>();
            seenBit = 1u << 2;
            if (at + size > desc.SizeInBytes) { stop = {"stream_truncated", type, at}; return false; }
            if (seenMask & seenBit) { stop = {"stream_subobject", type, at}; return false; }
            std::memcpy(&out.NodeMask, stream + at + InnerOffset<UINT>(), sizeof(out.NodeMask));
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO:
            size = SubobjectSize<D3D12_CACHED_PIPELINE_STATE>();
            seenBit = 1u << 3;
            if (at + size > desc.SizeInBytes) { stop = {"stream_truncated", type, at}; return false; }
            if (seenMask & seenBit) { stop = {"stream_subobject", type, at}; return false; }
            std::memcpy(&out.CachedPSO, stream + at + InnerOffset<D3D12_CACHED_PIPELINE_STATE>(), sizeof(out.CachedPSO));
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS:
            size = SubobjectSize<D3D12_PIPELINE_STATE_FLAGS>();
            seenBit = 1u << 4;
            if (at + size > desc.SizeInBytes) { stop = {"stream_truncated", type, at}; return false; }
            if (seenMask & seenBit) { stop = {"stream_subobject", type, at}; return false; }
            std::memcpy(&out.Flags, stream + at + InnerOffset<D3D12_PIPELINE_STATE_FLAGS>(), sizeof(out.Flags));
            break;
        default:
            stop = {"stream_subobject", type, at};
            return false; // another shader stage, graphics state, or unknown
        }
        seenMask |= seenBit;
        at += size;
    }
    if (at != desc.SizeInBytes)
    {
        stop = {"stream_truncated", 0u, at};
        return false;
    }
    if (!hasCs || !out.CS.pShaderBytecode || out.CS.BytecodeLength == 0)
    {
        stop.reason = "stream_no_compute_shader";
        return false;
    }
    return true;
}

// psorefused.1: a stream the provider created (either origin rule) that the parse refused: once per subobject type or
// reason, four lines at most. Once those are logged, refused streams are not walked.
void StreamRefused(const StreamStop& stop, const void* caller) noexcept
{
    if (!stop.reason) return;
    const bool subobject = !strcmp(stop.reason, "stream_subobject"), truncated = !strcmp(stop.reason, "stream_truncated");
    const uint64_t kind = 1ull << (subobject ? (std::min)(stop.type, 60u) : truncated ? 61 : !strcmp(stop.reason, "stream_alignment") ? 62 : 63);
    if (gPsoStreamLines.load(std::memory_order_relaxed) >= 4 || (gPsoStreamKinds.load(std::memory_order_relaxed) & kind)) return;
    const Origin origin = OriginOf(caller);
    if (!origin.strict && origin.provider < 0) return;
    if ((gPsoStreamKinds.fetch_or(kind) & kind) || gPsoStreamLines.fetch_add(1) >= 4) return;
    try
    {
        Log("cuda_pso_refused", std::string("\"reason\":\"") + stop.reason + "\"" + (subobject || truncated
            ? ",\"subobject_type\":" + std::to_string(stop.type) + ",\"offset\":" + std::to_string(stop.offset) : std::string()) +
            "," + OriginFields(caller, origin));
    }
    catch (...) {}
}

using CreateStreamFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device2*, const D3D12_PIPELINE_STATE_STREAM_DESC*, REFIID, void**);
XEFG_CUDA_NOINLINE HRESULT HandleCreatePipelineStateProvider(
    ID3D12Device2* self, const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID iid, void** out,
    void* caller, CreateStreamFn origStream)
{
    ScopedPsoHookGuard guard;
    gPsoHookStreamProvider.fetch_add(1u, std::memory_order_relaxed);
    if (!IsXeFgInitWindowOpen())
    {
        LogPsoOutsideInitSkipped("stream", desc ? static_cast<uint64_t>(desc->SizeInBytes) : 0u, false, caller);
        return origStream(self, desc, iid, out);
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc{};
    StreamStop stop{};
    const bool isComputeStream = desc && StreamComputeDesc(*desc, computeDesc, stop);
    if (isComputeStream)
    {
        gPsoHookStreamCompute.fetch_add(1u, std::memory_order_relaxed);
        if (PsoStreamRouteEnabled())
        {
            const auto origCompute = DeviceOriginal<CreateComputeFn>(self, kCreateComputePipelineState);
            if (origCompute)
            {
                const HRESULT routed = HandleComputePipelineStateCreation(
                    self, &computeDesc, iid, out, caller, true, origCompute);
                if (SUCCEEDED(routed))
                    return routed;
                if (out)
                    *out = nullptr;
                gPsoHookStreamRefused.fetch_add(1u, std::memory_order_relaxed);
            }
            else
            {
                gPsoHookStreamRefused.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }
    else
    {
        gPsoHookStreamRefused.fetch_add(1u, std::memory_order_relaxed);
    }

    const HRESULT result = origStream(self, desc, iid, out);
    if (SUCCEEDED(result) && desc && out && *out)
    {
        if (isComputeStream)
        {
            if (gState.load(std::memory_order_acquire) == State::Active)
                Recognize(self, computeDesc, iid, *out, caller);
        }
        else
        {
            StreamRefused(stop, caller);
        }
    }
    return result;
}

HRESULT STDMETHODCALLTYPE HookCreatePipelineState(ID3D12Device2* self, const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID iid, void** out)
{
    const auto origStream = DeviceOriginal<CreateStreamFn>(self, kCreatePipelineState);
    if (tInPsoHook)
        return origStream(self, desc, iid, out);

    void* const caller = _ReturnAddress();
    gPsoHookStreamCalls.fetch_add(1u, std::memory_order_relaxed);
    const CallerKind callerKind = desc ? ClassifyProviderCall(caller) : CallerKind::Other;
    if (callerKind == CallerKind::Other)
        return origStream(self, desc, iid, out);
    return HandleCreatePipelineStateProvider(self, desc, iid, out, caller, origStream);
}

// Every distinct vtable of the device's interfaces, with the highest interface level it serves.
template <class Interface>
void AddDeviceVtable(ID3D12Device* device, int level, std::vector<std::pair<void**, int>>& out)
{
    ComPtr<Interface> view;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&view)))) return;
    void** vtable = *reinterpret_cast<void***>(view.Get());
    for (auto& entry : out) if (entry.first == vtable) { entry.second = (std::max)(entry.second, level); return; }
    out.emplace_back(vtable, level);
}

// v17r106: ID3D12Device1::SetResidencyPriority hook and XEFG_RESIDENCY_PRIORITY control.
std::atomic<uint8_t> gResidencyMode{static_cast<uint8_t>(xefg_cuda_policy::ResidencyPriorityMode::Keep)};
std::once_flag gResidencyModeOnce;
std::atomic<uint64_t> gResidencyCalls{0};
std::atomic<uint64_t> gResidencyObjects{0};
std::atomic<uint64_t> gResidencyHigh{0};
std::atomic<uint32_t> gResidencyMaxRequested{0};

xefg_cuda_policy::ResidencyPriorityMode ActiveResidencyPriorityMode() noexcept
{
    std::call_once(gResidencyModeOnce, []() noexcept {
        char buf[64]{};
        const DWORD len = GetEnvironmentVariableA("XEFG_RESIDENCY_PRIORITY", buf, static_cast<DWORD>(sizeof(buf)));
        const std::string_view raw = (len > 0 && len < sizeof(buf)) ? std::string_view(buf, len) : std::string_view{};
        const auto parsed = xefg_cuda_policy::ParseResidencyPriorityMode(raw);
        gResidencyMode.store(static_cast<uint8_t>(parsed.mode), std::memory_order_release);
        if (!parsed.valid)
        {
            try
            {
                Log("residency_priority", "\"invalid_env\":\"" + xefg_cuda_policy::SanitizeJsonStringValue(raw) + "\",\"fallback\":\"keep\"");
            }
            catch (...) {}
        }
    });
    return static_cast<xefg_cuda_policy::ResidencyPriorityMode>(gResidencyMode.load(std::memory_order_acquire));
}

XEFG_CUDA_NOINLINE HRESULT HandleSetResidencyPriorityProvider(
    ID3D12Device1* self,
    UINT numObjects,
    ID3D12Pageable* const* ppObjects,
    const D3D12_RESIDENCY_PRIORITY* pPriorities,
    SetResidencyPriorityFn orig)
{
    gResidencyCalls.fetch_add(1u, std::memory_order_relaxed);
    gResidencyObjects.fetch_add(static_cast<uint64_t>(numObjects), std::memory_order_relaxed);

    if (pPriorities && numObjects > 0u)
    {
        uint64_t highCount = 0u;
        uint32_t localMax = 0u;
        for (UINT i = 0u; i < numObjects; ++i)
        {
            const uint32_t prio = static_cast<uint32_t>(pPriorities[i]);
            if (prio >= xefg_cuda_policy::kResidencyPriorityHigh)
                ++highCount;
            if (prio > localMax)
                localMax = prio;
        }
        if (highCount > 0u)
            gResidencyHigh.fetch_add(highCount, std::memory_order_relaxed);
        uint32_t curMax = gResidencyMaxRequested.load(std::memory_order_relaxed);
        while (localMax > curMax &&
               !gResidencyMaxRequested.compare_exchange_weak(curMax, localMax, std::memory_order_relaxed))
        {}
    }

    const auto mode = ActiveResidencyPriorityMode();
    if (mode == xefg_cuda_policy::ResidencyPriorityMode::Skip)
        return S_OK;
    if (mode == xefg_cuda_policy::ResidencyPriorityMode::Normal && pPriorities && numObjects > 0u)
    {
        if (numObjects <= 64u)
        {
            D3D12_RESIDENCY_PRIORITY normalBuf[64];
            for (UINT i = 0u; i < numObjects; ++i)
                normalBuf[i] = D3D12_RESIDENCY_PRIORITY_NORMAL;
            return orig(self, numObjects, ppObjects, normalBuf);
        }
        try
        {
            std::vector<D3D12_RESIDENCY_PRIORITY> normalVec(numObjects, D3D12_RESIDENCY_PRIORITY_NORMAL);
            return orig(self, numObjects, ppObjects, normalVec.data());
        }
        catch (...) {}
    }
    return orig(self, numObjects, ppObjects, pPriorities);
}

HRESULT STDMETHODCALLTYPE HookSetResidencyPriority(
    ID3D12Device1* self,
    UINT numObjects,
    ID3D12Pageable* const* ppObjects,
    const D3D12_RESIDENCY_PRIORITY* pPriorities)
{
    void* const caller = _ReturnAddress();
    const auto orig = DeviceOriginal<SetResidencyPriorityFn>(self, kSetResidencyPriority);
    if (!ProviderCall(caller))
        return orig(self, numObjects, ppObjects, pPriorities);
    return HandleSetResidencyPriorityProvider(self, numObjects, ppObjects, pPriorities, orig);
}

bool PatchDeviceBlobCacheOnly(ID3D12Device* device)
{
    std::vector<std::pair<void**, int>> vtables;
    AddDeviceVtable<ID3D12Device>(device, 0, vtables);
    AddDeviceVtable<ID3D12Device1>(device, 1, vtables);
    AddDeviceVtable<ID3D12Device2>(device, 2, vtables);
    AddDeviceVtable<ID3D12Device3>(device, 3, vtables);
    AddDeviceVtable<ID3D12Device4>(device, 4, vtables);
    AddDeviceVtable<ID3D12Device5>(device, 5, vtables);
    AddDeviceVtable<ID3D12Device6>(device, 6, vtables);
    AddDeviceVtable<ID3D12Device7>(device, 7, vtables);
    AddDeviceVtable<ID3D12Device8>(device, 8, vtables);
    AddDeviceVtable<ID3D12Device9>(device, 9, vtables);
    AddDeviceVtable<ID3D12Device10>(device, 10, vtables);
    if (vtables.empty())
        return false;
    const Hook hooks[] = {
        {kCreateComputePipelineState, reinterpret_cast<void*>(&HookCreateComputePipelineState)},
        {kCreateRootSignature, reinterpret_cast<void*>(&HookCreateRootSignature)},
        {kSetResidencyPriority, reinterpret_cast<void*>(&HookSetResidencyPriority)},
        {kCreatePipelineState, reinterpret_cast<void*>(&HookCreatePipelineState)}
    };
    for (const auto& [vtable, level] : vtables)
        if (!ApplyDevice(vtable, std::span<const Hook>(hooks, level >= 2 ? 4 : level >= 1 ? 3 : 2)))
            return false;
    return true;
}

bool PatchDevice(ID3D12Device* device, std::string& reason)
{
    std::vector<std::pair<void**, int>> vtables;
    AddDeviceVtable<ID3D12Device>(device, 0, vtables);
    AddDeviceVtable<ID3D12Device1>(device, 1, vtables);
    AddDeviceVtable<ID3D12Device2>(device, 2, vtables);
    AddDeviceVtable<ID3D12Device3>(device, 3, vtables);
    AddDeviceVtable<ID3D12Device4>(device, 4, vtables);
    AddDeviceVtable<ID3D12Device5>(device, 5, vtables);
    AddDeviceVtable<ID3D12Device6>(device, 6, vtables);
    AddDeviceVtable<ID3D12Device7>(device, 7, vtables);
    AddDeviceVtable<ID3D12Device8>(device, 8, vtables);
    AddDeviceVtable<ID3D12Device9>(device, 9, vtables);
    AddDeviceVtable<ID3D12Device10>(device, 10, vtables);
    // The provider's lists are created through these (ID3D12Device4 for CreateCommandList1).
    if (std::none_of(vtables.begin(), vtables.end(), [](const auto& entry) { return entry.second >= 4; }))
    { reason = "device4"; return false; }
    // ID3D12Device2 adds CreatePipelineState (streams), ID3D12Device4 CreateCommandList1.
    const Hook hooks[] = {{kCreateComputePipelineState, reinterpret_cast<void*>(&HookCreateComputePipelineState)},
        {kCreateCommandList, reinterpret_cast<void*>(&HookCreateCommandList)},
        {kCreateRootSignature, reinterpret_cast<void*>(&HookCreateRootSignature)},
        {kSetResidencyPriority, reinterpret_cast<void*>(&HookSetResidencyPriority)},
        {kCreatePipelineState, reinterpret_cast<void*>(&HookCreatePipelineState)},
        {kCreateCommandList1, reinterpret_cast<void*>(&HookCreateCommandList1)}};
    for (const auto& [vtable, level] : vtables)
        if (!ApplyDevice(vtable, std::span<const Hook>(hooks, level >= 4 ? 6 : level >= 2 ? 5 : level >= 1 ? 4 : 3)))
        { reason = "device_patch"; return false; }
    return true;
}

bool ProviderRange(HMODULE module, uintptr_t& begin, uintptr_t& end)
{
    if (!module) return false;
    const auto base = reinterpret_cast<const unsigned char*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;
    begin = reinterpret_cast<uintptr_t>(base);
    end = begin + nt->OptionalHeader.SizeOfImage;
    return true;
}

bool Contains(std::span<const unsigned char> bytes, const char* name)
{
    const size_t n = std::strlen(name) + 1; // with the terminator: exactly this symbol
    return std::search(bytes.begin(), bytes.end(), name, name + n) != bytes.end();
}

void MarkUnavailable(const std::string& reason, int64_t initMs = -1)
{
    ClearCrashLatchFile();   // no CUDA kernels will run in this session, so a later crash is not theirs
    gReason = reason;
    gState.store(State::Unavailable, std::memory_order_release);
    std::string extra;
    if (initMs >= 0)
        extra = ",\"init_ms\":" + std::to_string(initMs);
    Log("cuda_route", "\"state\":\"unavailable\",\"reason\":\"" + reason + "\",\"compute_capability\":\"" +
        std::to_string(gMajor) + "." + std::to_string(gMinor) + "\"" + extra);
}
}

void SetLog(LogFunction log) noexcept { gLog.store(log, std::memory_order_relaxed); }

void SetStackRecognition(bool enabled) noexcept { gStackRecognition.store(enabled, std::memory_order_relaxed); }

// The last step of Install, under its lock: from here on the route is on
static bool HookDevice(ID3D12Device* device, std::string& failure)
{
    ComPtr<IUnknown> identity;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&identity)))) { failure = "device_identity"; return false; }
    gIncrement = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    // The hooks check the device identity: it is published before they are installed.
    gDeviceIdentity = identity.Detach();
    gDevice = device;
    gDevice->AddRef();
    if (!PatchDevice(device, failure)) return false;
    gReason.clear();
    ClearCrashLatchFile();   // kernel creation survived; re-armed at the first launch
    gActive.store(true, std::memory_order_release);
    gState.store(State::Active, std::memory_order_release);
    return true;
}

// XEFG_CUDA_HOOKS_TEST=1, for the workflow and only on Windows' software renderer: the route's hooks without NVIDIA's driver. Every layer stays with
// XeFG's programs, so what else goes through those hooks can be tried where there is no such card
static bool IsHooksTest(uint32_t vendorId) noexcept
{
    wchar_t text[4]{};
    return vendorId == 0x1414u && GetEnvironmentVariableW(L"XEFG_CUDA_HOOKS_TEST", text, 4u) == 1u && text[0] == L'1';
}

bool Install(ID3D12Device* device, HMODULE providerModule, std::span<const unsigned char> fatbin, std::string& reason) noexcept
{
    std::lock_guard lock(gMutex);
    try
    {
        const auto state = gState.load(std::memory_order_acquire);
        std::string owner;
        const char* how{};
        ComPtr<ID3D12Device> native;
        if (state == State::Active)
        {
            ComPtr<IUnknown> identity;
            if (device && ResolveNative(device, native, owner, how) && SUCCEEDED(native->QueryInterface(IID_PPV_ARGS(&identity)))
                && identity.Get() == gDeviceIdentity)
            {
                uintptr_t begin{}, end{};
                if (ProviderRange(providerModule, begin, end) && begin == gProviderBegin) return true;
                reason = "other_provider_image";
                return false;
            }
            reason = "other_device";
            return false;
        }
        if (state != State::NotAttempted) { reason = gReason; return false; }
        if (!device) { MarkUnavailable("no_device"); reason = gReason; return false; }
        if (!ResolveNative(device, native, owner, how))
        {
            Log("cuda_route_device", "\"owner\":\"" + owner + "\",\"native\":\"unresolved\"");
            MarkUnavailable("wrapped_device");
            reason = gReason;
            return false;
        }
        if (native.Get() != device)
        {
            RecordWrappedOwner(owner);
            // The provider's runtime calls arrive from the wrapper's image (kept mapped: its device lives on).
            HMODULE wrapper{};
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                    static_cast<LPCWSTR>(*reinterpret_cast<void**>(device)), &wrapper)
                || !ProviderRange(wrapper, gWrapperBegin, gWrapperEnd))
            { MarkUnavailable("wrapper_image"); reason = gReason; return false; }
            Log("cuda_route_device", "\"owner\":\"" + owner + "\",\"native\":\"" + how + "\"");
        }
        device = native.Get(); // from here on, the runtime's device
        // dredtable.1: the runtime's image (kept mapped: the device lives on), whose class tables a list may keep.
        {
            HMODULE runtime{};
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                    static_cast<LPCWSTR>(*reinterpret_cast<void**>(device)), &runtime)
                || !ProviderRange(runtime, gRuntimeBegin, gRuntimeEnd))
                gRuntimeBegin = gRuntimeEnd = 0;
        }
        const LUID luid = device->GetAdapterLuid();
        const auto idInfo = adapter_identity::Probe(luid);
        if (IsHooksTest(idInfo.vendorId))
        {
            std::string failure = "provider_image";
            gCudaLayerOffMask.store(~0u, std::memory_order_release);
            if (!ProviderRange(providerModule, gProviderBegin, gProviderEnd) || !HookDevice(device, failure))
            { MarkUnavailable(failure); reason = gReason; return false; }
            Log("cuda_route", "\"state\":\"active\",\"test\":\"hooks_only\"");
            return true;
        }
        if (idInfo.vendorId != 0x10DE) { MarkUnavailable("not_nvidia"); reason = gReason; return false; }
        gBlobCache.LoadFromDisk(idInfo.vendorId, idInfo.deviceId, PipelinesMadeBy(idInfo.vendorId, luid));
        std::string name;
        if (!Capability(luid, gMajor, gMinor, name)) { MarkUnavailable("compute_capability_unknown"); reason = gReason; return false; }
        // Other architectures, and Turing without tensor cores, keep the DXIL port.
        if (!SupportedArchitecture(gMajor, gMinor, name))
        {
            MarkUnavailable(gMajor == 7 && gMinor == 5 ? "no_tensor_cores" : "unsupported_architecture");
            reason = gReason;
            return false;
        }
        // v17r64 Item 6: Cross-session crash-latch keyed by (build, device_id, driver_version).
        {
            xefg_cuda_policy::CrashLatchKey curKey{};
            curKey.build = std::string(__DATE__) + " " + std::string(__TIME__);
            curKey.deviceId = idInfo.deviceId;
            curKey.driverVersion = QueryAdapterDriverVersion(luid);

            wchar_t forceBuf[16]{};
            const DWORD forceLen = GetEnvironmentVariableW(L"XEFG_CUDA_FORCE", forceBuf, static_cast<DWORD>(std::size(forceBuf)));
            const bool forceOverride = (forceLen > 0 && forceLen < std::size(forceBuf)) &&
                xefg_cuda_policy::IsForceOverrideEnvValue(std::wstring_view(forceBuf, forceLen));

            xefg_cuda_policy::CrashLatchRecord stored{};
            const auto latchPath = CrashLatchPath();
            if (!latchPath.empty())
            {
                std::ifstream in(latchPath);
                if (in.is_open())
                {
                    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    stored = xefg_cuda_policy::ParseCrashLatchRecord(content);
                }
            }
            const auto decision = xefg_cuda_policy::EvaluateCrashLatch(stored, curKey, forceOverride);
            if (decision == xefg_cuda_policy::CrashLatchDecision::LatchedOff)
            {
                char devHex[16]{};
                std::snprintf(devHex, sizeof(devHex), "0x%04x", curKey.deviceId);
                gReason = "previous_session_crashed";
                gState.store(State::Disabled, std::memory_order_release);
                Log("cuda_route", "\"state\":\"latched_off\",\"reason\":\"previous_session_crashed\",\"device\":\"" +
                    std::string(devHex) + "\",\"driver\":\"" + curKey.driverVersion + "\"");
                reason = gReason;
                return false;
            }
            if (decision == xefg_cuda_policy::CrashLatchDecision::ForceOverride)
                Log("cuda_route", "\"state\":\"force_override\",\"reason\":\"xefg_cuda_force\"");

            // Arm latch BEFORE kernel creation; disarmed after kStableLaunchesThreshold launches or clean exit.
            gLatchKey = curKey;
            WriteCrashLatchFile({ true, curKey });
            gLatchArmed.store(true, std::memory_order_release);
        }
        // v17r64 Item 5: Per-layer CUDA disable mask (XEFG_CUDA_LAYER_OFF).
        {
            uint32_t offMask = 0u;
            std::vector<std::string> unknownTokens;
            wchar_t offEnv[512]{};
            const DWORD offLen = GetEnvironmentVariableW(L"XEFG_CUDA_LAYER_OFF", offEnv, static_cast<DWORD>(std::size(offEnv)));
            if (offLen > 0 && offLen < std::size(offEnv))
            {
                std::string offAscii;
                offAscii.reserve(offLen);
                for (DWORD k = 0; k < offLen; ++k)
                    offAscii.push_back(static_cast<char>(offEnv[k] & 0x7Fu));
                auto parsed = xefg_cuda_policy::ParseCudaLayerOffDetailed(offAscii);
                offMask = parsed.offMask;
                unknownTokens = std::move(parsed.unknown);
            }
            gCudaLayerOffMask.store(offMask, std::memory_order_release);
            if (offMask != 0u || !unknownTokens.empty())
                Log("cuda_layer_mask", xefg_cuda_policy::FormatCudaLayerOffJson(offMask, "env", unknownTokens));
        }
        if (fatbin.empty()) { MarkUnavailable("no_kernels"); reason = gReason; return false; }
        for (const char* name : kKernels)
            if (!Contains(fatbin, name)) { MarkUnavailable("kernel_missing"); reason = gReason; return false; }
        std::string failure;
        if (!LoadNvapi(gNvapi, failure)) { MarkUnavailable(failure); reason = gReason; return false; }
        if (!ProviderRange(providerModule, gProviderBegin, gProviderEnd)) { MarkUnavailable("provider_image"); reason = gReason; return false; }
        const auto createStart = std::chrono::steady_clock::now();
        for (size_t i = 0; i < std::size(kKernels); ++i)
        {
            void* handle{};
            const int created = GuardedCreate(gNvapi.create, device, fatbin.data(), uint32_t(fatbin.size()), kKernels[i], &handle);
            if (created != 0 || !handle)
            {
                // After a fault inside the driver nothing more is asked of it (the kernels already made stay).
                if (created != kNvFault)
                    for (size_t j = 0; j < i; ++j) { gNvapi.destroy(device, gKernels[j]); gKernels[j] = nullptr; }
                char code[16]{};
                snprintf(code, sizeof(code), "0x%08lX", gFaultCode.load(std::memory_order_relaxed));
                const auto failInitMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - createStart).count();
                MarkUnavailable(created == kNvFault ? std::string("kernel_create_fault_") + code : std::string("kernel_create_") + kKernels[i], failInitMs);
                reason = gReason;
                return false;
            }
            gKernels[i] = handle;
        }
        if (!HookDevice(device, failure)) { MarkUnavailable(failure); reason = gReason; return false; }
        const auto initMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - createStart).count();
        Log("cuda_route", "\"state\":\"active\",\"compute_capability\":\"" + std::to_string(gMajor) + "." + std::to_string(gMinor) +
            "\",\"kernels\":" + std::to_string(std::size(kKernels)) + ",\"layers\":" + std::to_string(std::size(kLayers)) +
            ",\"init_ms\":" + std::to_string(initMs) +
            ",\"device_vtables\":" + std::to_string(gDevicePatchCount.load()) + ",\"device\":\"" + how + "\"");
        return true;
    }
    catch (...)
    {
        MarkUnavailable("exception");
        reason = gReason;
        return false;
    }
}

void Disable(const char* reason) noexcept
{
    std::lock_guard lock(gMutex);
    if (gState.load() != State::NotAttempted) return;
    try { gReason = reason ? reason : "disabled"; } catch (...) {}
    gState.store(State::Disabled, std::memory_order_release);
    Log("cuda_route", std::string("\"state\":\"disabled\",\"reason\":\"") + (reason ? reason : "disabled") + "\"");
}

void SetEnabled(bool enabled) noexcept
{
    if (gState.load(std::memory_order_acquire) == State::Active && gActive.load(std::memory_order_relaxed) == enabled)
        return;
    std::lock_guard lock(gMutex);
    if (gState.load(std::memory_order_acquire) == State::Active)
    {
        gActive.store(enabled, std::memory_order_release);
        gCacheEpoch.fetch_add(1, std::memory_order_release);
    }
}

// The caller's list is where Execute records the provider's dispatches, and it may have been created before the
// route installed (or moved to a private table since), so its table can be one the route never hooked. Called
// from the Execute path, before the provider records.
void Adopt(ID3D12GraphicsCommandList* list) noexcept
{
    if (!list || gState.load(std::memory_order_acquire) != State::Active) return;
    void** fastTable = *reinterpret_cast<void***>(list);
    if (const ListTable* record = FindTable(fastTable); record && record->complete.load(std::memory_order_acquire)) return;
    try
    {
        std::lock_guard lock(gMutex);
        void** table = *reinterpret_cast<void***>(list);
        if (const ListTable* record = FindTable(table); record && record->complete.load(std::memory_order_acquire)) return;
        const D3D12_COMMAND_LIST_TYPE type = list->GetType();
        if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return;
        RetireDropped();
        if (const char* failure = AdoptList(list, type, nullptr))
        {
            if (!gExecuteListLogged.exchange(true))
                try { Log("cuda_list_refused", std::string("\"created\":\"execute\",\"reason\":\"") + failure +
                    "\",\"table\":\"" + Where(table) + "\""); } catch (...) {}
            return;
        }
        const ListTable* record = FindTable(table);
        const std::string kind = record && record->runtimeClass ? "runtime_class" : record && record->shared ? "shared" : "own";
        Log("cuda_list", std::string("\"created\":\"execute\",\"type\":\"") +
            (type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : "direct") + "\",\"table\":\"" + kind + "\"");
    }
    catch (...) {}
}

void SetAbPairState(bool active, bool launchCuda, void* passUser, AbPassBeginFn beginPass, AbPassEndFn endPass) noexcept
{
    gAbPairActive.store(active, std::memory_order_release);
    gAbPairLaunchCuda.store(launchCuda, std::memory_order_release);
    gAbPassUser.store(active ? passUser : nullptr, std::memory_order_release);
    gAbBeginPass.store(active ? beginPass : nullptr, std::memory_order_release);
    gAbEndPass.store(active ? endPass : nullptr, std::memory_order_release);
}

void BeginEval(ID3D12GraphicsCommandList* list, bool padSplat, const void* context) noexcept
{
    tEvalList = list;
    tEvalTable = list ? *reinterpret_cast<void***>(list) : nullptr;
    tChainPass = {};
    // Every layer has to be on: XEFG_CUDA_LAYER_OFF compares single ones
    if (gActive.load(std::memory_order_acquire) && !gChainMeasureSuspended.load(std::memory_order_relaxed))
        try
        {
            std::lock_guard lock(gChainMutex);
            gChain.Begin(tChainPass, reinterpret_cast<uintptr_t>(context),
                ChainAsked() && !gCudaLayerOffMask.load(std::memory_order_relaxed));
        }
        catch (...) { tChainPass = {}; }
    tEvalEpoch = gEvalEpoch.fetch_add(1, std::memory_order_relaxed) + 1u;
    tEvalPadSplat = padSplat && xefg_wmma::PaddedSplatReadyFor(xefg_splat_policy::kModelPorted16);
    tEvalWarpTimes = xefg_warp_times::Wants();
    tEvalWarpRoot = {};
    const bool abOn = gAbPairActive.load(std::memory_order_acquire);
    tEvalAbActive = abOn;
    tEvalLaunchCuda = abOn ? gAbPairLaunchCuda.load(std::memory_order_acquire) : true;
    tEvalPassUser = abOn ? gAbPassUser.load(std::memory_order_acquire) : nullptr;
    tEvalBeginPass = abOn ? gAbBeginPass.load(std::memory_order_acquire) : nullptr;
    tEvalEndPass = abOn ? gAbEndPass.load(std::memory_order_acquire) : nullptr;
}

void HandOverPassTiming(void*& user, AbPassBeginFn& beginPass, AbPassEndFn& endPass) noexcept
{
    user = tEvalPassUser;
    beginPass = std::exchange(tEvalBeginPass, nullptr);
    endPass = std::exchange(tEvalEndPass, nullptr);
    tEvalWarpTimes = false; // the hooks above these do that too (wmma_route.cpp), and bind and dispatch through these
}

void EndEval() noexcept
{
    tEvalList = nullptr;
    tEvalTable = nullptr;
    if (tChainPass.mode != xefg_cuda_chain::Pass::Mode::None)
        try
        {
            std::lock_guard lock(gChainMutex);
            gChain.End(tChainPass);
        }
        catch (...) {}
    tChainPass = {};
    tEvalPadSplat = false;
    tEvalWarpTimes = false;
    tEvalEpoch = 0;
    tEvalAbActive = false;
    tEvalLaunchCuda = true;
    tEvalPassUser = nullptr;
    tEvalBeginPass = nullptr;
    tEvalEndPass = nullptr;
}

void NotifySecondXeFgModule() noexcept
{
    gSecondXeFgModule.store(true, std::memory_order_release);
}

bool SecondXeFgModuleDetected() noexcept
{
    return gSecondXeFgModule.load(std::memory_order_acquire);
}

std::string ChainStatus()
{
    if (!Enabled()) return "off: needs_cuda";
    if (gCudaLayerOffMask.load(std::memory_order_relaxed)) return "off: XEFG_CUDA_LAYER_OFF";
    if (!ChainAsked()) return "off";
    std::lock_guard lock(gChainMutex);
    return gChain.Status();
}

void SetChainMeasureSuspended(bool off) noexcept { gChainMeasureSuspended.store(off, std::memory_order_relaxed); }

bool Enabled() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gActive.load(std::memory_order_acquire);
}

bool Installed() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active;
}

void InvalidateCache() noexcept
{
    gCacheEpoch.fetch_add(1, std::memory_order_release);
}

bool InstallBlobCacheOnly(ID3D12Device* device, HMODULE providerModule) noexcept
{
    static bool sBlobCacheOnlyInstalled = false;
    std::lock_guard lock(gMutex);
    try
    {
        if (gState.load(std::memory_order_acquire) == State::Active || sBlobCacheOnlyInstalled)
            return true;
        if (!device || !providerModule)
            return false;
        std::string owner;
        const char* how{};
        ComPtr<ID3D12Device> native;
        if (!ResolveNative(device, native, owner, how))
            return false;
        if (native.Get() != device)
        {
            RecordWrappedOwner(owner);
            HMODULE wrapper{};
            if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                    static_cast<LPCWSTR>(*reinterpret_cast<void**>(device)), &wrapper))
                ProviderRange(wrapper, gWrapperBegin, gWrapperEnd);
        }
        if (!ProviderRange(providerModule, gProviderBegin, gProviderEnd))
            return false;
        const auto idInfo = adapter_identity::Probe(native->GetAdapterLuid());
        gBlobCache.LoadFromDisk(idInfo.vendorId, idInfo.deviceId, PipelinesMadeBy(idInfo.vendorId, native->GetAdapterLuid()));
        if (!PatchDeviceBlobCacheOnly(native.Get()))
            return false;
        sBlobCacheOnlyInstalled = true;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

void ContextRetired() noexcept
{
    gBlobCache.ContextRetired();
    gBlobCache.SaveToDisk(true);
    if (gState.load(std::memory_order_acquire) != State::Active) return;
    try
    {
        std::lock_guard lock(gChainMutex);
        gChain.Forget();
    }
    catch (...) {}
    std::lock_guard lock(gMutex);
    Prune();
    RetireDropped();
}

void FlushBlobCache(bool soon) noexcept
{
    gBlobCache.SaveToDisk(soon);
}

PipelineCacheCounters PipelineCacheStats() noexcept
{
    const auto s = gBlobCache.SnapshotStats();
    return { s.hits, s.misses };
}

const void* DeviceMethodBefore(ID3D12Device* device, int slot) noexcept
{
    return device ? DeviceMethod(device, slot) : nullptr;
}

void ResetPsoHookStats() noexcept
{
    gPsoHookCalls.store(0, std::memory_order_relaxed);
    gPsoHookProviderStrict.store(0, std::memory_order_relaxed);
    gPsoHookProviderLayered.store(0, std::memory_order_relaxed);
    gPsoHookOther.store(0, std::memory_order_relaxed);
    gPsoHookOriginProbes.store(0, std::memory_order_relaxed);
    gPsoHookOriginProviderHits.store(0, std::memory_order_relaxed);
    gPsoHookMaxOriginFrames.store(-1, std::memory_order_relaxed);
    gPsoHookOtherCallerCount.store(0, std::memory_order_relaxed);
    gPsoHookStreamCalls.store(0, std::memory_order_relaxed);
    gPsoHookStreamCompute.store(0, std::memory_order_relaxed);
    gPsoHookStreamProvider.store(0, std::memory_order_relaxed);
    gPsoHookStreamRefused.store(0, std::memory_order_relaxed);
    gPsoOutsideInitSkipped.store(0, std::memory_order_relaxed);
    try
    {
        std::lock_guard lock(gPsoHookOtherCallersMutex);
        gPsoHookOtherCallers.clear();
    }
    catch (...) {}
}

PsoHookStats GetPsoHookStats() noexcept
{
    PsoHookStats out{};
    out.calls = gPsoHookCalls.load(std::memory_order_relaxed);
    out.providerStrict = gPsoHookProviderStrict.load(std::memory_order_relaxed);
    out.providerLayered = gPsoHookProviderLayered.load(std::memory_order_relaxed);
    out.other = gPsoHookOther.load(std::memory_order_relaxed);
    out.originProviderHits = gPsoHookOriginProviderHits.load(std::memory_order_relaxed);
    out.maxOriginFrames = gPsoHookMaxOriginFrames.load(std::memory_order_relaxed);
    out.streamCalls = gPsoHookStreamCalls.load(std::memory_order_relaxed);
    out.streamCompute = gPsoHookStreamCompute.load(std::memory_order_relaxed);
    out.streamProvider = gPsoHookStreamProvider.load(std::memory_order_relaxed);
    out.streamRefused = gPsoHookStreamRefused.load(std::memory_order_relaxed);
    out.outsideInit = gPsoOutsideInitSkipped.load(std::memory_order_relaxed);
    try
    {
        std::lock_guard lock(gPsoHookOtherCallersMutex);
        out.otherCallers = gPsoHookOtherCallers;
    }
    catch (...) {}
    return out;
}


void ResetResidencyPriorityStats() noexcept
{
    (void)ActiveResidencyPriorityMode();
    gResidencyCalls.store(0u, std::memory_order_relaxed);
    gResidencyObjects.store(0u, std::memory_order_relaxed);
    gResidencyHigh.store(0u, std::memory_order_relaxed);
    gResidencyMaxRequested.store(0u, std::memory_order_relaxed);
}

ResidencyPriorityStats GetResidencyPriorityStats() noexcept
{
    ResidencyPriorityStats out{};
    out.mode = static_cast<uint8_t>(ActiveResidencyPriorityMode());
    out.calls = gResidencyCalls.load(std::memory_order_relaxed);
    out.objects = gResidencyObjects.load(std::memory_order_relaxed);
    out.high = gResidencyHigh.load(std::memory_order_relaxed);
    out.maxRequested = gResidencyMaxRequested.load(std::memory_order_relaxed);
    return out;
}

std::string WrappedOwner()
{
    std::lock_guard lock(gWrappedOwnerMutex);
    return gWrappedOwner.empty() ? std::string("none") : gWrappedOwner;
}
void ForgetLayers() noexcept
{
    std::lock_guard lock(gMutex);
    gPipelineGeneration.fetch_add(1ull, std::memory_order_acq_rel);
    gCacheEpoch.fetch_add(1, std::memory_order_release);
    gAnyLayer.store(false, std::memory_order_release);
    for (auto& key : gKeys) key.store(nullptr, std::memory_order_relaxed);
    for (auto& value : gValues) value.store(0, std::memory_order_relaxed);
    for (auto* state : gHeld) state->Release();
    gHeld.clear();
    gLayerCount.store(0, std::memory_order_relaxed);
    gPipelineGeneration.fetch_add(1ull, std::memory_order_release);
    gBlobCache.Clear();
    SetAbPairState(false, true);
    // The provider's lists' own tables get their originals back and the lists are released.
    for (auto& table : gTables) Retire(table);
}

Status Snapshot() noexcept
{
    Status status;
    std::lock_guard lock(gMutex);
    status.state = gState.load(std::memory_order_acquire);
    status.major = gMajor;
    status.minor = gMinor;
    status.layers = gLayerCount.load(std::memory_order_relaxed);
    status.launches = gLaunches.load(std::memory_order_relaxed);
    status.fallbacks = gFallbacks.load(std::memory_order_relaxed);
    status.binds = gLayerBinds.load(std::memory_order_relaxed);
    try { status.reason = gReason; } catch (...) {}
    return status;
}

bool Launched() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gLaunches.load(std::memory_order_relaxed) != 0;
}

// Architectures with validated SASS in the fatbin: 7.5 (RTX 20), 8.6 (RTX 30; also runs RTX 40), 8.9 (RTX 40)
// and 12.0 (RTX 50). 12.1 (GB10) and 13.x remain excluded until validated on real hardware with guaranteed
// compute_120 PTX in the fatbin.
// Compute capability 7.5 also covers the Turing parts without tensor cores (TU116/TU117: GTX 16, MX, T-series
// such as the T1000); they keep the DXIL port, so 7.5 needs an RTX name or the Tesla T4.
bool SupportedArchitecture(int major, int minor, const std::string& name) noexcept
{
    if ((major == 8 && (minor == 6 || minor == 9)) || (major == 12 && minor == 0)) return true;
    if (major != 7 || minor != 5) return false;
    constexpr std::string_view t4 = " T4";
    return name.find("RTX") != std::string::npos
        || (name.size() >= t4.size() && name.compare(name.size() - t4.size(), t4.size(), t4) == 0);
}

ID3D12DescriptorHeap* NativeHeap(ID3D12DescriptorHeap* heap) noexcept
{
    try
    {
        ComPtr<ID3D12DescriptorHeap> native;
        if (!heap || !single_overlay::native::Unwrap(heap, native) || !native) return nullptr;
        return native.Detach();
    }
    catch (...) { return nullptr; }
}

std::span<const LayerInfo> Layers() noexcept { return kLayerInfos; }

// For the Vulkan route (see cuda_route.h): the log sink and the CUDA driver query that Install makes on D3D12
void NotifyCleanExit() noexcept { ClearCrashLatchFile(); }

void Report(const char* stage, const std::string& fields) noexcept { Log(stage, fields); }

bool AdapterCapability(const LUID& luid, int& major, int& minor, std::string& name) noexcept
{
    try { return Capability(luid, major, minor, name); }
    catch (...) { return false; }
}

void SetDeltaWarpD3d12Config(bool iniEnabled, bool isXmxPort, const wchar_t* programsDir, bool iniAllEnabled) noexcept
{
    gDeltaWarpIniEnabled.store(iniEnabled, std::memory_order_release);
    gDeltaWarpAllIniEnabled.store(iniAllEnabled, std::memory_order_release);
    gDeltaWarpXmxPort.store(isXmxPort, std::memory_order_release);
    try
    {
        std::lock_guard lock(gDeltaWarpD3d12Mutex);
        if (programsDir && programsDir[0] != L'\0')
        {
            if (gDeltaWarpProgramsDir != programsDir)
            {
                gDeltaWarpProgramsDir = programsDir;
                bool anyLoaded = false;
                for (const auto& v : gDeltaWarpProgram.variants)
                    if (v.loaded) { anyLoaded = true; break; }
                // A loaded program stays: a PSO creation on another thread may still be reading its bytes.
                if (!anyLoaded)
                    gDeltaWarpProgram.attempted = false;
            }
        }
    }
    catch (...)
    {
    }
}

bool DeltaWarpAllRequested() noexcept
{
    char buf[32]{};
    const DWORD len = GetEnvironmentVariableA("XEFG_DELTA_WARP_ALL", buf, static_cast<DWORD>(sizeof(buf)));
    const int env = VulkanPolicy::detail::ParseDeltaWarpBoolEnv(len > 0 && len < sizeof(buf) ? buf : nullptr);
    return env >= 0 ? env == 1 : Plugin::options.rewrittenWarpAll.load(std::memory_order_relaxed);
}

bool WarpConstantWeightsRequested() noexcept
{
    char buf[32]{};
    const DWORD len = GetEnvironmentVariableA("XEFG_WARP_CONSTANT_WEIGHTS", buf, static_cast<DWORD>(sizeof(buf)));
    const int env = VulkanPolicy::detail::ParseDeltaWarpBoolEnv(len > 0 && len < sizeof(buf) ? buf : nullptr);
    return env >= 0 ? env == 1 : Plugin::options.warpConstantWeights.load(std::memory_order_relaxed);
}

bool BeginDeltaWarpAllLatch(ID3D12Device* device) noexcept
{
    auto& l = gWarpAllLatch;
    std::lock_guard lock(l.mutex);
    if (!l.begun && device)
    {
        try
        {
            uint32_t vendorId = 0u;
            xefg_crash_latch::CrashLatchKey key{};
            key.build = std::string(__DATE__) + " " + std::string(__TIME__);   // without one the key isn't valid and nothing arms
            QueryAdapterVendorAndDeviceId(device, vendorId, key.deviceId);
            key.driverVersion = QueryAdapterDriverVersion(device->GetAdapterLuid());
            wchar_t forceBuf[32]{};
            const DWORD fLen = GetEnvironmentVariableW(L"XEFG_DELTA_WARP_ALL_FORCE", forceBuf, 32u);
            const bool force = fLen > 0 && fLen < 32u &&
                xefg_crash_latch::IsForceOverrideEnvValue(std::wstring_view(forceBuf, fLen));
            xefg_crash_latch::CrashLatchRecord stored{};
            if (const auto path = DeltaWarpD3d12CrashLatchPath(); !path.empty())
                if (std::ifstream in(path); in.is_open())
                {
                    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    stored = xefg_crash_latch::ParseCrashLatchRecord(content);
                }
            // Counts the launches it stays off, for one more try later, as the other latches do
            if (l.session.Begin(stored, key, force) == xefg_crash_latch::CrashLatchDecision::LatchedOff)
                l.session.CountFallback(WriteDeltaWarpD3d12CrashLatch);
        }
        catch (...) {}
        l.begun = true;
    }
    return l.session.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff;
}

bool ArmDeltaWarpAllLatch() noexcept
{
    std::lock_guard lock(gWarpAllLatch.mutex);
    return ArmWarpAllLatchLocked();
}

void EndDeltaWarpAllLatchBuild(bool armedHere, bool built) noexcept
{
    auto& l = gWarpAllLatch;
    std::lock_guard lock(l.mutex);
    if (armedHere && l.armed)
    {
        DeleteWarpAllLatchFile();
        l.armed = false;
    }
    if (built && !l.done)
        gWarpAllReady.store(true, std::memory_order_release);
}

void NoteDeltaWarpD3d12Execute() noexcept
{
    if (!gWarpAllReady.load(std::memory_order_acquire))
        return;
    auto& l = gWarpAllLatch;
    std::lock_guard lock(l.mutex);
    if (l.done)
        return;
    (void)ArmWarpAllLatchLocked();
    if (++l.executes >= VulkanPolicy::kDeltaWarpD3d12CrashLatchClearExecutes)
    {
        DeleteWarpAllLatchFile();
        l.armed = false;
        l.done = true;
        gWarpAllReady.store(false, std::memory_order_release);
    }
}

void NoteDeltaWarpAllCleanShutdown(bool deviceLost) noexcept
{
    auto& l = gWarpAllLatch;
    std::lock_guard lock(l.mutex);
    if (deviceLost || !l.armed)
        return;
    DeleteWarpAllLatchFile();
    l.armed = false; // the next evaluation writes it again
}

void SetDeltaWarpD3d12XmxPort(bool isXmxPort) noexcept
{
    gDeltaWarpXmxPort.store(isXmxPort, std::memory_order_release);
}

DeltaWarpD3d12Status GetDeltaWarpD3d12Status() noexcept
{
    std::lock_guard lock(gDeltaWarpD3d12Mutex);
    return gDeltaWarpLastStatus;
}

bool InstallProviderDescriptorHooks(ID3D12Device* device) noexcept
{
    if (!device) return false;
    std::lock_guard lock(gMutex);
    std::vector<std::pair<void**, int>> vtables;
    AddDeviceVtable<ID3D12Device>(device, 0, vtables);
    AddDeviceVtable<ID3D12Device1>(device, 1, vtables);
    AddDeviceVtable<ID3D12Device2>(device, 2, vtables);
    AddDeviceVtable<ID3D12Device3>(device, 3, vtables);
    AddDeviceVtable<ID3D12Device4>(device, 4, vtables);
    AddDeviceVtable<ID3D12Device5>(device, 5, vtables);
    AddDeviceVtable<ID3D12Device6>(device, 6, vtables);
    AddDeviceVtable<ID3D12Device7>(device, 7, vtables);
    AddDeviceVtable<ID3D12Device8>(device, 8, vtables);
    AddDeviceVtable<ID3D12Device9>(device, 9, vtables);
    AddDeviceVtable<ID3D12Device10>(device, 10, vtables);
    if (vtables.empty()) return false;
    const Hook hooks[] = {
        {kCreateDescriptorHeap, reinterpret_cast<void*>(&HookCreateDescriptorHeap)},
        {kCreateShaderResourceView, reinterpret_cast<void*>(&HookCreateShaderResourceView)},
        {kCreateUnorderedAccessView, reinterpret_cast<void*>(&HookCreateUnorderedAccessView)},
        {kCopyDescriptors, reinterpret_cast<void*>(&HookCopyDescriptors)},
        {kCopyDescriptorsSimple, reinterpret_cast<void*>(&HookCopyDescriptorsSimple)},
        {kCreatePlacedResource, reinterpret_cast<void*>(&HookCreatePlacedResource)},
    };
    for (const auto& [vtable, _level] : vtables)
    {
        if (!ApplyDeviceExtraSlots(vtable, hooks))
            return false;
    }
    return true;
}
}
