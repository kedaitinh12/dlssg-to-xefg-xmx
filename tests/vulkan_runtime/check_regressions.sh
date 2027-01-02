#!/usr/bin/env bash
# Linux regression tests, not a Windows or GPU validation.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
printf '#include "Windows.h"\n' > "$build/windows.h"
if [[ "${XEFG_REGRESS_PY_ONLY:-0}" != "1" ]]; then
common=(-std=c++20 -g -fsanitize=address,undefined -fno-sanitize-recover=all
    -I "$root/src" -I "$here/stubs")
g++ "${common[@]}" "$here/feature_chain_test.cpp" -o "$build/feature-chain"
"$build/feature-chain"
g++ "${common[@]}" "$here/deferred_window_test.cpp" -o "$build/deferred-window"
"$build/deferred-window"
g++ "${common[@]}" "$here/spirv_dot_fuse_test.cpp" -o "$build/spirv-dot-fuse"
"$build/spirv-dot-fuse" --real "$root/third_party/xefg_mfg_programs/vulkan"
g++ "${common[@]}" "$here/spirv_products_test.cpp" -o "$build/spirv-products"
"$build/spirv-products"
g++ "${common[@]}" "$here/rt_wave32_test.cpp" -o "$build/rt-wave32"
"$build/rt-wave32" "$root/third_party/xefg_mfg_programs/vulkan"
# ASan retains unused global provider tables and their Windows dependencies.
# The copy harness uses UBSan; the feature-chain test above uses both sanitizers.
g++ "${common[@]}" -fno-sanitize=address -I "$build" -ffunction-sections -fdata-sections -Wl,--gc-sections \
    '-D__declspec(x)=' -DNOMINMAX -DUNICODE -D_UNICODE -DWIN32_LEAN_AND_MEAN \
    -DVK_USE_PLATFORM_WIN32_KHR -DVK_NO_PROTOTYPES "$here/copy_test.cpp" -o "$build/copy"
"$build/copy"

g++ "${common[@]}" -I "$build" -DNOMINMAX -DUNICODE -D_UNICODE -DWIN32_LEAN_AND_MEAN \
    "$here/runtime_layout_test.cpp" -o "$build/runtime-layout"
"$build/runtime-layout"

# The U-Net chain of the CUDA path on the CPU, byte for byte against the kernels of a layer each, as the cards of the
# three architectures would run them
chain=(-std=c++20 -O2 -Wno-unknown-pragmas -I "$root/src" -I "$root/tests/cuda_chain" -I "$here/stubs")
waits=()
for arch in 750:75 860:86 1200:120; do
    g++ "${chain[@]}" "-D__CUDA_ARCH__=${arch%:*}" "-DEMU_SM=${arch#*:}" -c "$root/tests/cuda_chain/emu_kernels.cpp" -o "$build/emu${arch#*:}.o" & waits+=($!)
done
g++ "${chain[@]}" -c "$root/tests/cuda_chain/chain_test.cpp" -o "$build/chain_test.o" & waits+=($!)
for w in "${waits[@]}"; do wait "$w"; done
g++ "$build"/emu*.o "$build/chain_test.o" -o "$build/chain-test"
waits=()
for part in 75 86 120 runtime; do
    "$build/chain-test" "$part" > "$build/chain-$part.txt" & waits+=($!)
done
chain_ok=1
for w in "${waits[@]}"; do wait "$w" || chain_ok=0; done
grep -hE "FAILED|^==" "$build"/chain-*.txt
[[ $chain_ok == 1 ]]
else
    echo "skip: C++ harnesses (XEFG_REGRESS_PY_ONLY=1)"
fi

# The PowerShell in the packages' batch files, only read here: a slip in it would else be seen on Windows, after the whole build
if command -v pwsh >/dev/null; then
    for bat in "$root"/tools/package/*.bat; do
        XEMFG_BAT="$bat" pwsh -NoProfile -Command '$t = [IO.File]::ReadAllText($env:XEMFG_BAT); $e = $null
            [void][Management.Automation.Language.Parser]::ParseInput($t.Substring($t.LastIndexOf("#SCRIPT#") + 8), [ref]$null, [ref]$e)
            if ($e) { $e | ForEach-Object { "$($_.Extent.StartLineNumber): $($_.Message)" }; exit 1 }'
        echo "ok: $(basename "$bat") reads as PowerShell"
    done
else
    echo "not run: the packages' batch files, there is no pwsh"
fi

# Ensure Discover checks GetProcAddress range, calls OriginalXeFgExport, and Image::Read restores hooked prologue bytes.
python3 - <<PY
from pathlib import Path
host = Path("$root/src/host/XeFgHost.cpp").read_text()
rl = Path("$root/src/MfgPort/RuntimeLayout.h").read_text()

assert "MH_CreateHook(targetAddr, table[i].handler, &trampoline)" in host, "TryAttachInlineToModule must capture MinHook trampoline"
assert "table[i].assignOriginal(savedApi, trampoline)" in host, "gEatRealApi must store MinHook trampoline"
save_idx = host.find("gHookedPrologueCount.store(hookedCount, std::memory_order_release)")
apply_idx = host.find("MH_ApplyQueued()")
assert save_idx != -1 and apply_idx != -1 and save_idx < apply_idx, "Prologue bytes must be published before MH_ApplyQueued"
assert "void RestoreHookedBytes(" in host, "RestoreHookedBytes missing in XeFgHost.cpp"

disc_idx = rl.find("inline Layout Discover(")
assert disc_idx != -1, "Discover missing"
disc_body = rl[disc_idx:disc_idx + 1200]
assert "GetProcAddress(module" in disc_body, "Discover must use GetProcAddress for range check"
assert "OriginalXeFgExport(module" in disc_body, "Discover must call OriginalXeFgExport"
assert "reinterpret_cast<uintptr_t>(exportAddr)" in disc_body, "Discover range check must use exportAddr"

read_idx = rl.find("bool Read(uint32_t rva")
assert read_idx != -1, "Image::Read missing"
read_body = rl[read_idx:read_idx + 1200]
rpm_idx = read_body.find("ReadProcessMemory(")
restore_idx = read_body.find("RestoreHookedBytes(p,output,count)")
assert rpm_idx != -1 and restore_idx != -1 and rpm_idx < restore_idx, "Image::Read must call RestoreHookedBytes after ReadProcessMemory"
PY

# Ensure Vkd3dInterop Runtime::Evaluate unwraps overlay command-list proxies before ScopedCommandBufferInterop.
python3 - <<PY
from pathlib import Path
src = Path("$root/src/vulkan/Vkd3dInterop.cpp").read_text()
fn_idx = src.find("NGXResult Runtime::Evaluate(")
assert fn_idx != -1, "Runtime::Evaluate missing"
fn_body = src[fn_idx:fn_idx + 1200]
unwrap_idx = fn_body.find("single_overlay::native::Unwrap<ID3D12GraphicsCommandList>")
scoped_idx = fn_body.find("ScopedCommandBufferInterop scopedInterop(m_interop.Get(), interopCmdList)")
assert unwrap_idx != -1, "Unwrap call missing in Runtime::Evaluate"
assert scoped_idx != -1, "ScopedCommandBufferInterop must use interopCmdList"
assert unwrap_idx < scoped_idx, "Unwrap must run before ScopedCommandBufferInterop"
# (no quotes in the needle: the unquoted heredoc rewrites backslashes)
assert "vkd3d_interop" in fn_body and "cmdlist" in fn_body and "unwrapped" in fn_body and "wrapper" in fn_body, "Unwrap log missing"
PY

# Ensure MV edge fix menu option (Off / 1 / 2) is wired through Plugin -> FrameGenerator.
python3 - <<PY
from pathlib import Path
ph = Path("$root/src/Plugin.h").read_text()
pc = Path("$root/src/Plugin.cpp").read_text()
fg = Path("$root/src/FrameGenerator.cpp").read_text()
assert "mvEdgeFixMode" in ph, "Plugin.h missing mvEdgeFixMode"
assert '"MV edge fix"' in pc and '"MvEdgeFixMode"' in pc, "Plugin.cpp missing MV edge fix menu/INI key"
assert "Plugin::options.mvEdgeFixMode.load" in fg, "FrameGenerator.cpp must read Plugin::options.mvEdgeFixMode"
PY

# Ensure native Vulkan GPU profiler reads XEFG_GPU_PROFILER and logs 60-frame averages with api=vulkan.
python3 - <<PY
from pathlib import Path
vr = Path("$root/src/vulkan/VulkanRuntime.cpp").read_text()
assert "XEFG_GPU_PROFILER" in vr, "VulkanRuntime.cpp must read XEFG_GPU_PROFILER"
assert "ShouldEnableVkGpuProfiler" in vr, "VulkanRuntime.cpp must use ShouldEnableVkGpuProfiler"
assert "ProfRingSlots" in vr, "VulkanRuntime.cpp must use ProfRingSlots"
assert "GPU time (60-frame avg)" in vr, "VulkanRuntime.cpp missing 60-frame avg GPU time log"
assert "api=vulkan" in vr, "VulkanRuntime.cpp missing api=vulkan tag in GPU time log"
assert "f.profGenFrames[profWriteSlot] = f.exec.frameCount" in vr, "profiler must count generated frames per recording (range.count)"
assert "profWindowRealFrames >= Feature::kProfLogWindow" in vr, "GPU time window must count real frames, not recordings"
PY

# Ensure v17r85 Step 0 real-swapchain probe hooks CreateSwapChainForHwnd strictly under thread-local Init scope.
python3 - <<PY
from pathlib import Path
host = Path("$root/src/host/XeFgHost.cpp").read_text()
assert "thread_local SwapChainCaptureScopeState* t_scCapture" in host, "Missing thread-local swapchain capture flag"
assert host.count("ScopedSwapChainCapture scCapture(probe || warp || reflex);") >= 2, "ScopedSwapChainCapture must wrap both D3D12InitFromSwapChainDesc and D3D12InitFromSwapChain"
assert host.count("const bool warp = hostAttached && xemfg_warp::host::Wanted();") >= 2 and host.count("const bool reflex = hostAttached && WantsReflexQueue(hSwapChain);") >= 2, "apart from the probe, the swap chain is only captured for Frame Warp and for Reflex on NVIDIA's cards"
assert "ShouldProbeSwapChain(hSwapChain)" in host and "XEFG_SC_PROBE" in host, "probe hooks only on AMD or with XEFG_SC_PROBE"
snap = host.find("SnapshotSwapChain(pInitParams->pApplicationSwapChain)")
init = host.find("api.D3D12InitFromSwapChain(", snap)
assert snap != -1 and init != -1 and snap < init, "the application swapchain must be read before Init (XeFG may release it)"
assert "single_overlay::native::Unwrap<IDXGISwapChain>" in host, "Missing COM unwrap on captured swapchain"
assert "D3D12GetSwapChainPtr" in host and "xefg_swapchain_probe" in host, "Missing proxy comparison and xefg_swapchain_probe log"
PY

# Ensure v17r86 collapsible menu groups have unique IDs, no Menu.* INI keys, and every active kAllKeys option stays drawn.
python3 - <<PY
import re
from collections import Counter
from pathlib import Path

pc = Path("$root/src/Plugin.cpp").read_text()
# 1. Unique Group("id", ...) IDs
group_ids = re.findall(r'Group\("([^"]+)"', pc)
assert len(group_ids) >= 7, f"Expected >= 7 menu groups, found {group_ids}"
assert len(group_ids) == len(set(group_ids)), f"Duplicate Group IDs: {group_ids}"

# 2. No SetBool/SetInt for Menu.* keys
menu_keys = re.findall(r'api->Set(?:Bool|Int)\(self,\s*"(Menu\.[^"]+)"', pc)
assert not menu_keys, f"Group state must stay session-only, found INI writes: {menu_keys}"

# 3. Every active key in kAllKeys still appears in menu drawing code
k_match = re.search(r'kAllKeys\[\]\s*=\s*\{(.*?)\};', pc, re.S)
assert k_match, "kAllKeys missing"
all_keys = re.findall(r'"([^"]+)"', k_match.group(1))
legacy_non_ui = {"CoopRdna3RegMode", "CoopMatTune", "CleanerUiLayer", "HudTierModeVersion"}

draw_start = pc.find("void DrawVulkanRuntime()")
draw_end = pc.find("void DrawTab(void*)")
assert draw_start != -1 and draw_end != -1
draw_body = pc[draw_start:draw_end]
set_counts = Counter(re.findall(r'api->Set(?:Bool|Int)\(self,\s*"([^"]+)"', draw_body))
for key in all_keys:
    if key in legacy_non_ui:
        continue
    expected = 2 if key == "NetworkPath" else 1
    assert set_counts[key] == expected, f"Key {key} expected {expected} SetBool/SetInt in menu, got {set_counts[key]}"

# 4. And the other way round: what the menu can write, Default Settings puts back. VulkanHooks is what keeps a Vulkan game with a bad driver starting
not_reset = set(set_counts) - set(all_keys) - {"VulkanHooks"}
assert not not_reset, f"Default Settings doesn't put back {sorted(not_reset)}"
# 5. The buttons know where each setting is that they set, and Undo each one that is kept
each = pc[pc.index("void EachOption(F&& f)"):]
each = set(re.findall(r'\bf\("([^"]+)"', each[:each.index("\n\t}\n")]))
table = Path("$root/src/PerfOptions.h").read_text()
table = re.findall(r'^\t\{ "(\w+)", (?:nullptr|"XEFG_)', table[table.index("kSettings[] = {"):], re.M)
assert len(table) >= 35 and not set(table) - each, f"Not in EachOption: {sorted(set(table) - each)}"
ini_only = {k for k in all_keys if k.startswith(("Ssgi", "Ssr"))} | {"RayReconstruction", "OwnRr", "OpenRr", "NetworkPath", "HudTierModeVersion"}
assert not set(all_keys) - each - ini_only, f"Undo doesn't know {sorted(set(all_keys) - each - ini_only)}"
PY

# Ensure v17r87 ParkedContext reuse drops on every exit path and logs overlay_exit at shutdown.
python3 - <<PY
from pathlib import Path
cl = Path("$root/src/ContextLifecycle.h").read_text()
fg = Path("$root/src/FrameGenerator.cpp").read_text()
ex = Path("$root/src/Exports.cpp").read_text()
vk = Path("$root/src/vulkan/Vkd3dInterop.cpp").read_text()

assert "ContextReuseKeyMatches" in cl and "ShouldDropParked" in cl, "ContextLifecycle.h missing reuse helpers"
assert "OverlayUnwrapStats" in cl, "ContextLifecycle.h missing OverlayUnwrapStats"
assert r'context_reuse \"state\":\"adopted\"' in fg and r'context_reuse \"state\":\"dropped\"' in fg, "FrameGenerator.cpp missing context_reuse logs"
assert 'DropParkedContext("vram_guard")' in fg, "VRAM guard must drop parked context"
assert 'DropParkedContext("route_changed")' in fg, "Route replacement must drop parked context"
assert 'DropParkedContext("device_removed")' in fg, "Device removed must drop parked context"
assert "TryParkContext()" in ex and "SweepParkedContext(nowMs)" in ex, "Exports.cpp must park and sweep context via background reaper"
assert 'DropParkedContext("shutdown")' in ex and "LogOverlayExit()" in ex, "Exports.cpp shutdown must drop parked context and log overlay_exit"
park = fg[fg.find("bool FrameGenerator::TryParkContext()"):]
park = park[:park.find("auto sigs = ActiveGpuSignals();")]
assert "settings.useWmmaBridge" in park and "sharedTexturesMode" in park, "WMMA bridge contexts must not be parked"
assert "kContextReuseMvEdgeFix" in fg and "kContextReuseUnjitter" in fg, "reuse key must cover every Settings field that recreates a context"
assert "OverlayUnwrapStats::Record" in vk, "Vkd3dInterop.cpp must record unwrapped command lists for overlay_exit"
assert r'overlay_exit \"unwrapped_lists\":' in fg, "FrameGenerator.cpp missing overlay_exit log"
PY

# Ensure v17r88 host-mode HudTier is wired cleanly into ExecuteGuard and XeFgHost.
python3 - <<PY
from pathlib import Path
eg = Path("$root/src/MfgPort/ExecuteGuard.h").read_text()
hp = Path("$root/src/host/XeFgHostPolicy.h").read_text()
hc = Path("$root/src/host/XeFgHost.cpp").read_text()

assert "SetHostPostExecute" in eg and "hasPatchedExecParams" in eg and "runHostHudPost" in eg, "ExecuteGuard.h missing host post-execute hook"
assert "AssessHostHudResources" in hp and "PlanHostHudExecute" in hp, "XeFgHostPolicy.h missing host HudTier policy"
assert "static HostHudTierRuntime* rt = new HostHudTierRuntime();" in hc, "host HudTier runtime must not be destroyed at DLL unload"
assert "PrepareHostHudPreExecute" in hc and "PostHostHudExecute" in hc, "XeFgHost.cpp missing host HudTier pre/post handlers"
assert "ExecuteGuard::SetHostPostExecute(&PostHostHudExecute)" in hc, "XeFgHost.cpp must register PostHostHudExecute"
assert "RestoreXeFgDescriptorHeap" in hc and "SetDescriptorHeaps" in hc, "XeFgHost.cpp must restore XeFG descriptor heap after HudTierPass"
assert "ResetHostHudRuntime()" in hc, "XeFgHost.cpp Impl_Destroy must reset host HudTier runtime"
PY

# Ensure v17r89 NVIDIA LinAlg K32 Rtx30/Rtx50 keeps GB202 (0x2B80-0x2BFF) scope and CI payload wiring.
python3 - <<PY
from pathlib import Path
vp = Path("$root/src/vulkan/VulkanPolicy.h").read_text()
wr = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
hl = Path("$root/src/MfgPort/Wmma/xefg_linalg_layers.hlsl").read_text()
ps = Path("$root/tools/GenerateXeFgNativeWmma17.ps1").read_text()
by = Path("$root/.github/workflows/build.yml").read_text()

assert "0x2B80u" in vp and "0x2BFFu" in vp and "SelectNvidiaLinAlgProfile" in vp, "VulkanPolicy.h missing GB202 profile selector"
assert "XEFG_NVIDIA_LINALG_PROFILE" in wr and "SelectNvidiaLinAlgProfile" in wr, "wmma_route.cpp missing profile selection"
assert "LINALG_K32_PROFILE" in hl, "xefg_linalg_layers.hlsl missing LINALG_K32_PROFILE"
assert "linalg_k32_rtx50" in ps and "LINALG_K32_PROFILE=50" in ps, "GenerateXeFgNativeWmma17.ps1 missing linalg_k32_rtx50"
assert "linalg_k32_rtx50" in by, "build.yml missing linalg_k32_rtx50 payload build"
PY

# Ensure v17r92 GPU profiler is wired into Vkd3dInterop with non-blocking availability readback and api=vkd3d_interop log.
python3 - <<PY
from pathlib import Path
vp = Path("$root/src/vulkan/Vkd3dInteropPolicy.h").read_text()
vc = Path("$root/src/vulkan/Vkd3dInterop.cpp").read_text()

assert "ShouldEnableInteropGpuProfiler" in vp and "GpuProfilerWindow" in vp, "Vkd3dInteropPolicy.h missing GPU profiler policy"
assert "VK_QUERY_RESULT_64_BIT" in vc and "VK_QUERY_RESULT_WAIT_BIT" not in vc, "Vkd3dInterop.cpp must use non-blocking query readback"
assert "api=vkd3d_interop" in vc and "XEFG_GPU_PROFILER" in vc, "Vkd3dInterop.cpp missing api=vkd3d_interop log"
assert "m_vkDestroyQueryPool" in vc, "Vkd3dInterop.cpp Shutdown must destroy query pool"
PY

# Ensure v17r90 built-in AmdLinAlgUnlock runs from XeFgEarlyBootstrap (never DllMain), patches OpenAdapter12
# after origLoadLibraryExW with a one-shot atomic_flag, yields to standalone .asi, latches off after 2 unclean
# sessions, and shares the kernelbase!LoadLibraryExW hook with VulkanHost.
python3 - <<PY
from pathlib import Path
pol = Path("$root/src/AmdLinAlgUnlockPolicy.h").read_text()
cpp = Path("$root/src/AmdLinAlgUnlock.cpp").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()
vh  = Path("$root/src/vulkan/VulkanHost.cpp").read_text()
vcx = Path("$root/dlssg-to-xefg.vcxproj").read_text()

assert "kCapsLinearAlgebraTier = 1110" in pol and "kMaxConsecutiveUncleanSessions = 2u" in pol, "AmdLinAlgUnlockPolicy.h missing constants"
assert "DllMain" not in cpp, "AmdLinAlgUnlock.cpp must not define or run from DllMain"
assert "std::atomic_flag gOpenAdapterPatched" in cpp and "PatchOpenAdapter12Export" in cpp, "AmdLinAlgUnlock.cpp must patch OpenAdapter12 with one-shot atomic_flag"
assert "AmdLinAlgUnlock.asi" in cpp and "Log::PreviousSessionUnclean()" in cpp, "AmdLinAlgUnlock.cpp must yield to .asi and check PreviousSessionUnclean"
st = cpp.find("CheckTarget(checks)"); hk = cpp.find("EnsureLoadLibraryHookLocked(why))")
assert st != -1 and hk != -1 and st < hk, "RDNA 3 and AMD signature checks must run before the LoadLibraryExW hook is armed"
assert "AmdLinAlgUnlock::Start(tag);" in plg, "Plugin.cpp XeFgEarlyBootstrap must call AmdLinAlgUnlock::Start"
assert "RegisterLoadLibraryObserver" in vh and 'MH_CreateHookApiEx(L"kernelbase", "LoadLibraryExW"' not in vh, "VulkanHost.cpp must share LoadLibraryExW hook via RegisterLoadLibraryObserver"
assert r"src\\AmdLinAlgUnlock.cpp" in vcx, r"dlssg-to-xefg.vcxproj must compile AmdLinAlgUnlock.cpp"
PY

# Ensure v17r91 diagnostic completion stamp uses WriteBufferImmediate (ID3D12GraphicsCommandList2) only,
# never falls back to CopyBufferRegion, counts missing CommandList2 as unknown, and logs/resets cleanly.
python3 - <<PY
from pathlib import Path
ed = Path("$root/src/EvalDiagnosticsPolicy.h").read_text()
fh = Path("$root/src/FrameGenerator.h").read_text()
fc = Path("$root/src/FrameGenerator.cpp").read_text()

assert "CompletionStampRing" in ed and "SlotKind::Unknown" in ed, "EvalDiagnosticsPolicy.h missing CompletionStampRing"
assert "CompletionStampDiag completionStamp;" in fh, "FrameGenerator.h missing completionStamp"
assert "WriteBufferImmediate" in fc and "ID3D12GraphicsCommandList2" in fc, "FrameGenerator.cpp missing WriteBufferImmediate stamp"
assert "QueryFileSha256" in Path("$root/src/AmdLinAlgUnlock.cpp").read_text() and "version={}, sha256={}" in Path("$root/src/AmdLinAlgUnlock.cpp").read_text(), "AmdLinAlgUnlock.cpp must log target version and sha256 when armed"
assert "completion_stamp [D3D12" in fc and 'LogAndReset("release")' in fc and 'LogAndReset("periodic")' in fc, "FrameGenerator.cpp missing completion_stamp log/reset"
assert "HarvestResult::Late" in ed and "pending_" in ed, "a stamp not landed yet must not count as incomplete (late/pending)"
assert 'if (release)\n\t\tring.FlushRemaining(mapped);' in fc, "only the release log may flush the stamp ring"
# Verify CompletionStampDiag implementation itself has no CopyBufferRegion fallback
stamp_section = fc.split("CompletionStampDiag::EnsureReady")[1].split("NativeExecBench::EnsureReady")[0]
assert "CopyBufferRegion" not in stamp_section, "CompletionStampDiag must never use CopyBufferRegion fallback"
PY

# Ensure v17r93 forwards OptiPluginInit from EarlyLoader.asi to main DLL when FGOutput=XeFG,
# guards against duplicate OptiPluginInit in Plugin.cpp, and falls back read-only to [Plugin.XeMFG XMX].
python3 - <<PY
from pathlib import Path
elc = Path("$root/src/loader/EarlyLoaderCore.h").read_text()
el  = Path("$root/src/loader/EarlyLoader.cpp").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()

assert 'key == "fgoutput" && section == "framegen"' in elc, "EarlyLoaderCore.h must parse FGOutput only under [FrameGen]"
assert "IsXeFgOutput" in elc and "ParseIniSection" in elc, "EarlyLoaderCore.h missing IsXeFgOutput/ParseIniSection"
assert "std::atomic<HMODULE> gMainModule" in el, "EarlyLoader.cpp must store main DLL handle in atomic"
assert 'plugin_api \\\"forward\\\":\\\"main_dll\\\",\\\"fg_output\\\":\\\"xefg\\\",\\\"result\\\":' in el, "EarlyLoader.cpp missing plugin_api forward log"
i_early = plg.find("if (IsEarlyCopy())")
i_guard = plg.find("sPluginInitialized.exchange(true")
i_assign = plg.find("api = optiApi;")
assert i_early != -1 and i_guard != -1 and i_assign != -1 and i_early < i_guard < i_assign, "Plugin.cpp duplicate_init guard must sit after IsEarlyCopy() and before api = optiApi"
assert 'duplicate_init' in plg, "Plugin.cpp missing duplicate_init log"
assert 'plugin_settings \\\"section\\\":\\\"dlssg_to_xefg_loader\\\",\\\"fallback\\\":\\\"{}\\\"' in plg, "Plugin.cpp missing plugin_settings fallback log"
assert '"Plugin." + provider' in plg, "Plugin.cpp must derive the fallback section from the provider folder"
PY

# Ensure v17r94 mirrors warn/error and whitelisted status lines to OptiScaler.log with rate limiting and env kill switch.
python3 - <<PY
from pathlib import Path
om  = Path("$root/src/OptiLogMirror.h").read_text()
lg  = Path("$root/src/Log.cpp").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()

assert "OPTI_API_HAS(optiApi, Log)" in om, "OptiLogMirror.h must guard api->Log with OPTI_API_HAS"
assert "kDefaultMaxLinesPerSecond = 20u" in om, "OptiLogMirror.h must rate-limit to 20 lines/sec"
assert "XEFG_OPTI_LOG_MIRROR" in lg, "Log.cpp must support XEFG_OPTI_LOG_MIRROR=0 kill switch"
assert "kDefaultSessionCap = 2000u" in om, "OptiLogMirror.h must cap mirrored lines per session"
assert lg.count("m->TryMirror(") == 1, "Log.cpp must mirror only from Log::Write (never from ~LogSession)"
i_shut = lg.find("if (IsProcessShuttingDownImpl())\n\t\treturn;\n\tif (auto* m = OptiMirror())")
assert i_shut != -1, "Log::Write must skip the mirror while the process shuts down"
assert "Log::SetOptiScalerLogSink(api, self);" in plg, "Plugin.cpp must register OptiScaler log sink after assigning api and self"
i_assign = plg.find("api = optiApi;")
i_sink   = plg.find("Log::SetOptiScalerLogSink(api, self);")
assert i_assign != -1 and i_sink != -1 and i_assign < i_sink, "SetOptiScalerLogSink must be called after api = optiApi"
PY

# Ensure v17r95 displays XeFG output host-mode status in DrawStatus() when wrapper is idle.
python3 - <<PY
from pathlib import Path
pol = Path("$root/src/PluginStatusPolicy.h").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()

assert 'XeFG output mode: ' in pol, "PluginStatusPolicy.h missing 'XeFG output mode: ' prefix"
i_draw = plg.find("void DrawStatus()")
assert i_draw != -1, "Plugin.cpp missing DrawStatus()"
i_loaded = plg.find("if (state != XeFG::LoadState::Loaded)", i_draw)
assert i_loaded != -1, "Plugin.cpp missing LoadState::Loaded check after DrawStatus idle branch"
draw_block = plg[i_draw:i_loaded]
i_else = draw_block.rfind("\t\telse\n\t\t{")
assert i_else != -1, "DrawStatus() missing final else branch"
else_block = draw_block[i_else:]
i_eval = else_block.find("PluginStatusPolicy::EvaluateHostStatus(")
i_idle = else_block.find('api->TextDisabled("Idle");')
assert i_eval != -1 and i_idle != -1 and i_eval < i_idle, "DrawStatus() must evaluate host status in else branch before Idle fallback"
PY

# Ensure v17r96 applies XEFG_* env overrides via Plugin::ApplyEnvOverrides() in both OptiPluginInit and NGX Init
# (priority: env > OptiScaler.ini > Auto) and keeps EnvOverridePolicy.h registered in vcxproj.
python3 - <<PY
from pathlib import Path
pol = Path("$root/src/EnvOverridePolicy.h").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()
exp = Path("$root/src/Exports.cpp").read_text()
vke = Path("$root/src/ExportsVulkan.cpp").read_text()
vcx = Path("$root/dlssg-to-xefg.vcxproj").read_text()

assert "ParseNetworkPathEnv" in pol and "ParseBoolEnv" in pol, "EnvOverridePolicy.h missing ParseNetworkPathEnv/ParseBoolEnv"
assert "Windows.h" not in pol and "windows.h" not in pol, "EnvOverridePolicy.h must not include Windows headers"

i_opti = plg.find("bool OptiPluginInit(")
assert i_opti != -1, "Plugin.cpp missing OptiPluginInit"
opti_body = plg[i_opti:]
assert 'GetEnvironmentVariableW(L"XEFG_SHARE_FLOWS"' not in opti_body, "OptiPluginInit must not read XEFG_SHARE_FLOWS directly (moved to ApplyEnvOverrides)"
assert 'GetEnvironmentVariableW(L"XEFG_HOST"' in opti_body, "OptiPluginInit must keep XEFG_HOST handling"

i_net = opti_body.find('"NetworkPath"')
i_apply = opti_body.find("Plugin::ApplyEnvOverrides();")
assert i_net != -1 and i_apply != -1 and i_net < i_apply, "OptiPluginInit must call Plugin::ApplyEnvOverrides() after reading NetworkPath"

assert "Plugin::ApplyEnvOverrides();" in exp, "Exports.cpp must call Plugin::ApplyEnvOverrides() in standalone NGX Init"
assert "Plugin::ApplyEnvOverrides();" in vke, "ExportsVulkan.cpp must call Plugin::ApplyEnvOverrides() in standalone Vulkan NGX Init"
assert r"src\\EnvOverridePolicy.h" in vcx, r"dlssg-to-xefg.vcxproj must list src\\EnvOverridePolicy.h"
PY

# Ensure v17r97 binds at most one libxess_fg.dll per process (first-bound wins), XeFgHost never calls XeFG::Resolve,
# MfgKernels::Install verifies module identity, and xefg_rdna2_pass_ab_test.bat checks active=16 and non-empty passes CSV.
python3 - <<PY
from pathlib import Path
xh = Path("$root/src/XeFG.h").read_text()
xc = Path("$root/src/XeFG.cpp").read_text()
xl = Path("$root/src/XeFGLoader.cpp").read_text()
xp = Path("$root/src/XeFGLoaderPolicy.h").read_text()
ho = Path("$root/src/host/XeFgHost.cpp").read_text()
mk = Path("$root/src/MfgKernels.cpp").read_text()
bat = Path("$root/tools/xefg_rdna2_pass_ab_test.bat").read_bytes()

assert "bool BindOrMatch(HMODULE module);" in xh, "XeFG.h must declare BindOrMatch(HMODULE)"
assert "bool Resolve(HMODULE" not in xh, "XeFG.h must not expose public Resolve(HMODULE)"
assert "DecideModuleBind(" in xp and "DecideModuleBind(" in xc, "XeFG.cpp must use XeFGLoaderPolicy::DecideModuleBind"
assert "XeFG::Resolve(" not in ho, "XeFgHost.cpp must not call XeFG::Resolve directly"
assert "XeFG::BindOrMatch(" in ho, "XeFgHost.cpp must call XeFG::BindOrMatch"
assert "second_xefg_module" in ho, "XeFgHost.cpp must log second_xefg_module on conflict"
assert "XeFG::Resolve(" not in xl, "XeFGLoader.cpp must not call XeFG::Resolve directly"
gp = Path("$root/tools/XeFgGraphProbe.cpp").read_text()
assert "XeFG::Resolve(" not in gp, "tools/XeFgGraphProbe.cpp must use XeFG::BindOrMatch (CI builds it)"
assert "XeFG::BindOrMatch(" in xl, "XeFGLoader.cpp must call XeFG::BindOrMatch"
assert "reuse_bound" in xl, "XeFGLoader.cpp must reuse already-bound module and log reuse_bound"
assert "installedModule" in mk and "state.installedModule != module" in mk, "MfgKernels::Install must verify module match"

bat_txt = bat.decode("utf-8")
assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b""), "xefg_rdna2_pass_ab_test.bat must preserve CRLF line endings"
assert "First XeFG::Execute: model=16 (active=16)" in bat_txt, "bat must detect model 16 via First XeFG::Execute: model=16 (active=16)"
assert "falling back to DP4a model 18" in bat_txt, "bat must detect fallback to model 18"
assert "second_xefg_module" in bat_txt and "XEFG_HOST=0" in bat_txt, "bat must hint XEFG_HOST=0 when second_xefg_module is present"
assert "GTR 1" in bat_txt, "bat must require >1 line in passes CSV before setting passes=yes"
PY

# Ensure v17r98 supports upstream DLSSG_TO_XEFG_SHARE_FLOWS / DLSSG_TO_XEFG_HALF_INPUTS aliases in ApplyEnvOverrides()
# with XEFG_* > DLSSG_TO_XEFG_* precedence, empty treated as unset, invalid primary blocking alias, and *_src logging.
python3 - <<PY
from pathlib import Path
pol = Path("$root/src/EnvOverridePolicy.h").read_text()
plg = Path("$root/src/Plugin.cpp").read_text()

assert "ParseUpstreamBoolEnv" in pol and "ResolveAliasedBoolEnv" in pol, "EnvOverridePolicy.h missing v17r98 alias helpers"
assert "DLSSG_TO_XEFG_SHARE_FLOWS" in plg and "DLSSG_TO_XEFG_HALF_INPUTS" in plg, "Plugin.cpp missing upstream env aliases"
assert "ResolveAliasedBoolEnv(" in plg, "Plugin.cpp must route aliased env vars through ResolveAliasedBoolEnv"
assert '"share_flows_src"' in plg and '"half_inputs_src"' in plg, "Plugin.cpp must log *_src when an upstream alias is used"
PY

# Ensure v17r99 exposes upstream-aligned DotSupportLevel (None/Usable/Preferred), wires host mode DotProduct port
# (CheckDotProducts + ResolveDotPortGate + Release on destroy), and removes CheckDotProductsPreferred.
python3 - <<PY
from pathlib import Path
pol = Path("$root/src/MfgPort/Dp4aPerformancePolicy.h").read_text()
dnh = Path("$root/src/MfgPort/Dp4aNetworkPort.h").read_text()
dnc = Path("$root/src/MfgPort/Dp4aNetworkPort.cpp").read_text()
fg  = Path("$root/src/FrameGenerator.cpp").read_text()
ho  = Path("$root/src/host/XeFgHost.cpp").read_text()

assert "enum class DotSupportLevel" in pol and "ResolveDotSupport(" in pol and "FormatDotPortSupportLog(" in pol
assert "CheckDotProducts(" in dnh and "CheckDotProductsPreferred" not in dnh
assert "CheckDotProducts(" in dnc and "XEFG_DOT_PORT" in dnc and "DLSSG_TO_XEFG_DOT" in dnc and '"dot_port"' in dnc
assert "CheckDotProductsPreferred" not in fg and "xefg_wave_matrix::Probe(" in fg
assert "Dp4aNetworkPort.h" in ho
assert "xefg_dp4a_port::SetLog(" in ho
assert "xefg_wave_matrix::Probe(" in ho
assert "xefg_network_port::ResolveNetworkPortBackend(" in ho
assert "outCtx.dp4aDotPort" in ho and "outCtx.dp4aDotWaveSize" in ho
assert "xefg_dp4a_port::Release(" in ho
PY

# Ensure v17r100 fixes ClassifyAmdArch (0x1506/0x13C0 RDNA2, 0x73F0 RDNA3), adds shared AdapterArch.h,
# removes isRdna2 parameter from CheckDotProducts, and removes /*isRdna2=*/false in XeFgHost.cpp.
python3 - <<PY
from pathlib import Path
vp  = Path("$root/src/vulkan/VulkanPolicy.h").read_text()
aa  = Path("$root/src/MfgPort/AdapterArch.h").read_text()
dnh = Path("$root/src/MfgPort/Dp4aNetworkPort.h").read_text()
dnc = Path("$root/src/MfgPort/Dp4aNetworkPort.cpp").read_text()
ho  = Path("$root/src/host/XeFgHost.cpp").read_text()
vcx = Path("$root/dlssg-to-xefg.vcxproj").read_text()
syn = Path("$root/tests/vulkan_runtime/check_syntax.sh").read_text()

i_r3 = vp.find("// RDNA 3 / 3.5")
i_r2 = vp.find("// RDNA 2 (gfx103x:")
assert i_r3 != -1 and i_r2 != -1 and i_r3 < i_r2
r3_block = vp[i_r3:i_r2]
r2_block = vp[i_r2:i_r2 + 900]
assert "0x1506u" not in r3_block, "RDNA 3 branch must not contain Mendocino 0x1506"
assert "0x73F0u" in r3_block, "RDNA 3 branch must contain Navi 33 0x73F0 before RDNA 2"
assert "0x1506u" in r2_block and "0x13C0u" in r2_block, "RDNA 2 branch must contain 0x1506 and 0x13C0"

assert "ClassifyAdapter(" in aa and "adapter_identity::Probe(" in aa
assert "CheckDotProducts(ID3D12Device* device, uint32_t vendorId)" in dnh
assert "isRdna2" not in dnh, "CheckDotProducts declaration must not accept isRdna2"
assert "adapter_arch::ClassifyAdapterInfo(" in dnc
assert "/*isRdna2=*/false" not in ho, "XeFgHost.cpp must not pass /*isRdna2=*/false"
assert "arch_mismatch" in ho
assert r"src\\MfgPort\\AdapterArch.h" in vcx
assert "src/MfgPort/AdapterArch.h" in syn
PY

# Ensure v17r101 (B5) adds pure NetworkPortPolicy.h, minimal WaveMatrix (None/DotProduct/LinAlg) with
# lazy per-device cached self-test shared with wmma_route, NetworkPortBackend INI + env, and wires
# FrameGenerator + XeFgHost cleanly.
python3 - <<PY
from pathlib import Path
np  = Path("$root/src/MfgPort/NetworkPortPolicy.h").read_text()
wmh = Path("$root/src/MfgPort/WaveMatrix.h").read_text()
wmc = Path("$root/src/MfgPort/WaveMatrix.cpp").read_text()
wr  = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
plh = Path("$root/src/Plugin.h").read_text()
plc = Path("$root/src/Plugin.cpp").read_text()
fg  = Path("$root/src/FrameGenerator.cpp").read_text()
ho  = Path("$root/src/host/XeFgHost.cpp").read_text()
vcx = Path("$root/dlssg-to-xefg.vcxproj").read_text()
syn = Path("$root/tests/vulkan_runtime/check_syntax.sh").read_text()

assert "<Windows.h>" not in np and "<d3d12.h>" not in np, "NetworkPortPolicy.h must stay Windows/D3D12-free"
assert "ResolveNetworkPortBackend(" in np and "ResolveLinAlgShape(" in np and "FormatNetworkPortLog(" in np
assert "RecordExternalLinAlgSelfTest(" in wmh and "TryGetCachedLinAlgSelfTest(" in wmh and "Release(" in wmh
assert "xefg_dp4a_port::CheckDotProducts(" in wmc and "xefg_wmma::ProbeLinAlgCaps(" in wmc and "xefg_wmma::RunLinAlgWmmaSelfTest(" in wmc
assert "xefg_wave_matrix::TryGetCachedLinAlgSelfTest(" in wr and "xefg_wave_matrix::RecordExternalLinAlgSelfTest(" in wr
assert "networkPortBackend" in plh
assert "NetworkPortBackend" in plc and "XEFG_NETWORK_PORT_BACKEND" in plc
assert "xefg_wave_matrix::Probe(" in fg and "xefg_wave_matrix::Release(" in fg and "network_port " in fg
assert "xefg_wave_matrix::Probe(" in ho and "xefg_wave_matrix::Release(" in ho and "network_port " in ho
assert r"src\\MfgPort\\NetworkPortPolicy.h" in vcx
assert r"src\\MfgPort\\WaveMatrix.h" in vcx
assert r"src\\MfgPort\\WaveMatrix.cpp" in vcx
assert "src/MfgPort/NetworkPortPolicy.h" in syn
assert "src/MfgPort/WaveMatrix.h" in syn
assert "src/MfgPort/WaveMatrix.cpp" in syn
PY

# Ensure v17r102 (B6) wires upstream Model-18 LinAlg DXIL kernels (K16/K32/K32Rtx50/K32Emu/K32EmuRtx50),
# switches WaveMatrix cache key to LUID, selects NVIDIA LinAlg tuning profile, and registers all 12 new
# shader headers in dlssg-to-xefg.vcxproj.
python3 - <<PY
from pathlib import Path
np  = Path("$root/src/MfgPort/NetworkPortPolicy.h").read_text()
wmh = Path("$root/src/MfgPort/WaveMatrix.h").read_text()
wmc = Path("$root/src/MfgPort/WaveMatrix.cpp").read_text()
dnh = Path("$root/src/MfgPort/Dp4aNetworkPort.h").read_text()
dnc = Path("$root/src/MfgPort/Dp4aNetworkPort.cpp").read_text()
pc  = Path("$root/src/MfgPort/Dp4aShaders/PortCoarse.h").read_text()
eg  = Path("$root/src/MfgPort/ExecuteGuard.h").read_text()
wr  = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
fg  = Path("$root/src/FrameGenerator.cpp").read_text()
ho  = Path("$root/src/host/XeFgHost.cpp").read_text()
vcx = Path("$root/dlssg-to-xefg.vcxproj").read_text()

assert "ResolveLinAlgConvConfig(" in np and "IsLinAlgK32Shape(" in np and "linalg_tuning" in np
assert "linAlgRtx50" in wmh and "linAlgProfileReason" in wmh
assert "DeviceLuidKey(" in wmc and "SelectNvidiaLinAlgProfile(" in wmc
assert "struct RunConfig" in dnh
assert "LinAlgConvBlob(" in dnc and "UNetLinAlgVariants(" in dnc and "RefineInBlob(" in dnc
assert "PortRepackConvK32" in pc and "PortRepackUNetK32" in pc
assert "dp4aPortBackend" in eg and "dp4aLinAlgShape" in eg and "dp4aLinAlgRtx50" in eg
assert "xefg_dp4a_port::RunConfig" in wr
assert "netPortDecision.backend != xefg_network_port::NetworkPortBackend::None" in fg
assert "hostNetPortDecision.backend != xefg_network_port::NetworkPortBackend::None" in ho
for hdr in [
    "PortConvLinAlg.h",
    "PortConvLinAlgK32.h",
    "PortConvLinAlgK32Emu.h",
    "PortConvLinAlgK32EmuRtx50.h",
    "PortConvLinAlgK32Rtx50.h",
    "PortLinAlgK32Emu.h",
    "PortRefineLinAlg.h",
    "PortUNetLinAlg.h",
    "PortUNetLinAlgK32.h",
    "PortUNetLinAlgK32Emu.h",
    "PortUNetLinAlgK32EmuRtx50.h",
    "PortUNetLinAlgK32Rtx50.h",
]:
    assert (Path("$root/src/MfgPort/Dp4aShaders") / hdr).is_file(), f"missing {hdr}"
    assert rf"src\\MfgPort\\Dp4aShaders\\{hdr}" in vcx, f"vcxproj missing {hdr}"
# v17r102 review: U-Net size class thresholds match upstream (and MfgUNetChainPolicy.h), upstream tuning alias read
assert "pixels <= 700000ULL ? 0 : pixels <= 1500000ULL ? 1 : 2" in dnc
assert "640ULL * 360ULL" not in dnc
assert 'L"DLSSG_TO_XEFG_LINALG_TUNING"' in wmc

# v17r103: Part A (D3D12 EnableInterp=0 resume reset) & Part B (HAGS probe + log)
fgr = (Path("$root/src/FgResetPolicy.h")).read_text()
fgh = (Path("$root/src/FrameGenerator.h")).read_text()
aid = (Path("$root/src/MfgPort/AdapterIdentity.h")).read_text()
hgp = (Path("$root/src/MfgPort/HagsPolicy.h")).read_text()
assert "kInterpResume" in fgr and '"interp_resume"' in fgr
assert "struct InterpResumeSimulator" in fgr
assert "bool resumeReset = false;" in fgh
# Verify !enableInterpFlag invalidates frames and arms resumeReset without touching outputs
interp_off_idx = fg.index("if (!enableInterpFlag)")
interp_off_block = fg[interp_off_idx:interp_off_idx + 450]
assert "f.valid = false;" in interp_off_block
assert "context->resumeReset = true;" in interp_off_block
assert "++context->shareFlowsGeneration;" in interp_off_block
assert "context->resumeReset" in fg and "FgResetPolicy::kInterpResume" in fg
# HAGS policy + D3DKMT probe + once-per-LUID logging in DLSSG & Host
assert r"src\\MfgPort\\HagsPolicy.h" in vcx
assert "kKmtQaiWddm27Caps = 70" in aid and "ProbeHags(" in aid and "FormatHagsJson(" in aid
assert 'Log::Info("hags {}", adapter_identity::FormatHagsJson(hags))' in fg
assert 'Log::Info("hags {}", adapter_identity::FormatHagsJson(hags))' in ho
assert "State::Unknown" in hgp and "State::AwaitingRestart" in hgp
# HwSchMode key path keeps its backslashes (single ones were C++ escapes: the read always failed)
assert "SYSTEM" + chr(92) * 2 + "CurrentControlSet" + chr(92) * 2 + "Control" + chr(92) * 2 + "GraphicsDrivers" in aid

# v17r104: Frame Warp D0 log-only probe (opt-in via XEFG_WARP_PROBE=1)
wpp = (Path("$root/src/WarpProbePolicy.h")).read_text()
wph = (Path("$root/src/WarpProbe.h")).read_text()
wpc = (Path("$root/src/WarpProbe.cpp")).read_text()
assert "class AxisCalibrator" in wpp and "ExtractCameraDeltaFromViewMatrix" in wpp
assert "class LagEstimator" in wpp and "class WarpProbeSession" in wpp
assert "XEFG_WARP_PROBE" in wpc
assert "GetRawInputData" in wpc and "GetRawInputBuffer" in wpc
assert "MOUSE_MOVE_ABSOLUTE" in wpc and "RIM_TYPEMOUSE" in wpc
assert "NEXTRAWINPUTBLOCK(" not in wpc  # needs QWORD, undeclared in the MSVC build (CI #514)
assert 'Log::Info("warp_probe {}", logJson)' in wpc
assert "src" + chr(92) + "WarpProbe.cpp" in vcx
assert "src" + chr(92) + "WarpProbe.h" in vcx
assert "src" + chr(92) + "WarpProbePolicy.h" in vcx
assert "sizeof(xefg_swapchain_frame_constant_data_t) == 152" in ho
assert "warp_probe::ObserveFrame" in ho and "warp_probe::ObserveFrame" in fg
assert "warp_probe::NotifyHardReset()" in ho and "warp_probe::NotifyReset()" in fg and "warp_probe::NotifyHardReset()" in fg
assert "kInputRingSize = 8" in wpp and "kLagModeWindows = 5" in wpp and "kLagSwitchStreak = 2" in wpp
assert "void SoftReset()" in wpp and "void HardReset()" in wpp and "EstimateRawLagFrames" in wpp
assert "lag_raw" in wpp
# A parked XeFG context must not be torn down by static destruction at exit (#515 crash after Session end)
fgx = (Path("$root/src/FrameGenerator.cpp")).read_text()
assert "static std::optional<ParkedContextEntry>& gParkedContext = *new std::optional<ParkedContextEntry>();" in fgx
assert "static std::optional<ParkedContextEntry> gParkedContext;" not in fgx

# v17r105: HookCreateComputePipelineState diagnostic-only pso_hook telemetry (no behavior change)
cr_cpp = (Path("$root/src/MfgPort/Cuda/cuda_route.cpp")).read_text()
cr_h = (Path("$root/src/MfgPort/Cuda/cuda_route.h")).read_text()
cp_h = (Path("$root/src/MfgPort/Cuda/CudaPolicy.h")).read_text()
dp_cpp = (Path("$root/src/MfgPort/Dp4aNetworkPort.cpp")).read_text()
wm_cpp = (Path("$root/src/MfgPort/Wmma/wmma_route.cpp")).read_text()
assert "kPsoHookMaxOtherCallers = 3u" in cp_h and "kPsoHookMaxOriginProbes = 64u" in cp_h
assert "FormatPsoHookLogJson(" in cp_h
assert "ResetPsoHookStats()" in cr_h and "GetPsoHookStats()" in cr_h
assert "ClassifyProviderCall(" in cr_cpp and "RecordPsoHookOther(" in cr_cpp
assert "gPsoHookOriginProbes.load(std::memory_order_relaxed) < xefg_cuda_policy::kPsoHookMaxOriginProbes" in cr_cpp
assert "gPsoCoarseCount.fetch_add(" in dp_cpp and "gPsoRefineCount.fetch_add(" in dp_cpp and "gPsoUNetCount.fetch_add(" in dp_cpp
assert "gDot4TaggedLayers.fetch_add(" in wm_cpp and "GetDot4TaggedLayerCount()" in wm_cpp
assert 'Log::Info("pso_hook {}", xefg_cuda_policy::FormatPsoHookLogJson(psoDiag))' in fg
assert 'Log::Info("pso_hook {}", xefg_cuda_policy::FormatPsoHookLogJson(psoDiag))' in ho
assert "xefg_cuda::ResetPsoHookStats();" in fg and "xefg_cuda::ResetPsoHookStats();" in ho
assert "xefg_dp4a_port::ResetPipelineStats();" in fg and "xefg_dp4a_port::ResetPipelineStats();" in ho

# v17r106: Phần A (XEFG_RESIDENCY_PRIORITY) & Phần B (diagnostic-only StallWatchdog + bounded HostPresentWait)
sw_h = (Path("$root/src/StallWatchdog.h")).read_text()
hp_cpp = (Path("$root/src/pacing/HostPresentWait.cpp")).read_text()
hp_h = (Path("$root/src/pacing/HostPresentWaitPolicy.h")).read_text()
qf_h = (Path("$root/src/D3D12QueueFence.h")).read_text()
eg_h = (Path("$root/src/MfgPort/ExecuteGuard.h")).read_text()
vw_cpp = (Path("$root/src/vulkan/D3D12VulkanWmma.cpp")).read_text()

assert "kSetResidencyPriority = 46" in cr_cpp
assert "HookSetResidencyPriority" in cr_cpp
assert "XEFG_RESIDENCY_PRIORITY" in cr_cpp
assert "FormatResidencyPriorityLogJson(" in cp_h
assert 'Log::Info("residency_priority {}", xefg_cuda_policy::FormatResidencyPriorityLogJson(resDiag))' in fg
assert 'Log::Info("residency_priority {}", xefg_cuda_policy::FormatResidencyPriorityLogJson(resDiag))' in ho
assert "xefg_cuda::ResetResidencyPriorityStats();" in fg and "xefg_cuda::ResetResidencyPriorityStats();" in ho

# Diagnostic-only watchdog: must never call ->Signal( on a fence for auto-recovery
assert "->Signal(" not in sw_h
assert "XEFG_TEST_FENCE_STALL_MS" in sw_h
assert "fg_direct_bridge_wait" in fg and "fg_caller_direct_wait" in fg
assert "vk_wmma_shared_wait" in vw_cpp
assert "StallWatchdog::RecordModFence(" in qf_h
assert "StallWatchdog::ScopedExecute" in eg_h
assert "StallWatchdog::ScopedEvaluate" in fg
assert "StallWatchdog::OnContextReady(" in fg and "StallWatchdog::OnContextReady(" in ho

# No WaitForSingleObject(..., INFINITE) on frame hot paths
assert "ComputeBoundedTimerWaitMs" in hp_h and "ComputeBoundedTimerWaitMs" in hp_cpp
import re
for hot_path in (hp_cpp, fg, qf_h, ho):
    assert not re.search(r"WaitForSingleObject\s*\([^;]*\bINFINITE\b", hot_path)
# v17r106 review: OriginOf's provider is a frame distance (-1 = none), never used as a bool
crc = Path("$root/src/MfgPort/Cuda/cuda_route.cpp").read_text()
assert "isProvider = OriginOf(caller).provider;" not in crc
assert "OriginOf(caller).provider >= 0" in crc or "if (!ProviderCall(caller))" in crc

# v17r109: ID3D12Device2::CreatePipelineState stream telemetry & compute-only provider routing
assert "stream_calls" in cp_h and "stream_compute" in cp_h and "stream_provider" in cp_h and "stream_refused" in cp_h
assert "ParsePsoStreamRouteEnabled(" in cp_h
assert "streamCalls" in cr_h and "streamCompute" in cr_h and "streamProvider" in cr_h and "streamRefused" in cr_h
assert "XEFG_PSO_STREAM_ROUTE" in crc
assert "ScopedPsoHookGuard" in crc and "thread_local bool tInPsoHook" in crc
assert "HandleComputePipelineStateCreation(" in crc
assert "StreamComputeDesc(" in crc
assert "level >= 2 ? 4 : level >= 1 ? 3 : 2" in crc
assert "psoDiag.streamCalls = psoHook.streamCalls;" in fg
assert "psoDiag.streamCalls = psoHook.streamCalls;" in ho

# v17r116b (X0 + System32 d3dcompiler + 4004B log-only splat + XEFG_DUMP_PSO_BYTES)
sp_h = Path("$root/src/MfgPort/ShaderPort.h").read_text()
hud_cpp = Path("$root/src/HudTierPass.cpp").read_text()
d3dc_h = Path("$root/src/D3DCompilerLoader.h").read_text()
assert "ThreadLocalShaderPortKeySlot" not in sp_h and "ThreadLocalShaderPortKeySlot" not in cp_h and "ThreadLocalShaderPortKeySlot" not in crc
assert "ShaderPortLastKeySlot" not in cp_h
assert "GlobalShaderPortKeyMap().Record(" in sp_h
assert "GlobalShaderPortKeyMap().Lookup(" in crc
assert "ShaderPortKeySource::Supplied" in sp_h
assert "ShaderPortKeySource::Replaced" in sp_h
assert "ShaderPortKeySource::Miss" in sp_h
assert "FormatComputePassName(" in cp_h and "ParseShaderPortKeyFamily(" in cp_h and "FormatPsoRoleLogJson(" in cp_h
assert "LogProviderPsoRoleOnce(" in crc
assert 'Log("pso_role", xefg_cuda_policy::FormatPsoRoleLogJson(fields))' in crc
assert 'mfg_port::Event("shader_miss"' in sp_h and 'std::to_string(decodedBytes)' in sp_h
assert "IsLogOnlySplatByteSize(" in sp_h
assert "XEFG_DUMP_PSO_BYTES" in crc and 'Log("pso_dump",' in crc
assert "GetSystemDirectoryW" in d3dc_h and "LoadLibraryW(full.c_str())" in d3dc_h and "LoadSystemD3DCompile(" in d3dc_h
assert "LoadSystemD3DCompile()" in hud_cpp and 'LoadLibraryW(L"d3dcompiler_47.dll")' not in hud_cpp
assert "LoadSystemD3DCompile()" in fg and 'LoadLibraryW(L"d3dcompiler_47.dll")' not in fg

# v17r110b: per-SplatKind padded splat readiness (PaddedSplatReadyFor) + non-yellow XeFG version info
spp_h = Path("$root/src/MfgPort/SplatPaddedPolicy.h").read_text()
wr_h = Path("$root/src/MfgPort/Wmma/wmma_route.h").read_text()
wr_cpp = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
dp_h = Path("$root/src/MfgPort/Dp4aPerformancePolicy.h").read_text()
pl_cpp = Path("$root/src/Plugin.cpp").read_text()
assert "PaddedSplatReadyForModel(" in spp_h and "SplatKindMaskForModel(" in spp_h
assert "bool PaddedSplatReadyFor(int32_t model) noexcept;" in wr_h
assert "gPaddedSplatReadyMask" in wr_cpp and "bool PaddedSplatReadyFor(int32_t model) noexcept" in wr_cpp
assert "xefg_wmma::PaddedSplatReadyFor(settings.model)" in fg
assert "xefg_wmma::PaddedSplatReadyFor(xefg_splat_policy::kModelPorted16)" in crc
assert "xefg_wmma::PaddedSplatReadyFor(model)" in ho
assert "FormatPaddedSplatUnavailableInfo(" in dp_h and "Padded splat not ready" not in dp_h
assert "FormatPaddedSplatUnavailableInfo(" in pl_cpp

# v17r113 (X0-CUDA): per-pass GPU timestamping in CUDA HookDispatch + AbRoute::Cuda
ab_h = Path("$root/src/Timing/AbPolicy.h").read_text()
cr_h = Path("$root/src/MfgPort/Cuda/cuda_route.h").read_text()
assert "Cuda = 5," in ab_h and 'case AbRoute::Cuda:   return "cuda";' in ab_h
assert 'else if (v == "cuda") s.route = AbRoute::Cuda;' in ab_h
assert "const char* LookupPassName(ID3D12PipelineState* pso) noexcept;" in wr_h
assert "const char* LookupPassName(ID3D12PipelineState* pso) noexcept" in wr_cpp
assert "void SetAbPairState(bool active, bool launchCuda," in cr_h and "bool Installed() noexcept;" in cr_h
assert "tEvalBeginPass(tEvalPassUser, self," in crc and "tEvalEndPass(tEvalPassUser, self);" in crc
assert "const bool allowCuda = !tEvalAbActive || tEvalLaunchCuda;" in crc
assert "xefg_cuda::SetAbPairState(false, true);" in fg
assert "xefg_cuda::SetAbPairState(tryCuda," in fg
assert "const bool passTimingHookActive = tryDot4 || tryCuda;" in fg

# v17r113b: never resolve or overwrite NetworkPath in menu while ActiveApi::Unknown (Idle)
pl_h = Path("$root/src/Plugin.h").read_text()
assert "MenuShouldResolvePath(" in pl_h and "ResolveMenuPath(" in pl_h and "MenuPathDisabled(" in pl_h
assert "const bool backendKnown = Plugin::MenuShouldResolvePath(curApi);" in pl_cpp
assert "if (backendKnown)" in pl_cpp and "Plugin::ResolveMenuPath(" in pl_cpp
assert "Plugin::MenuPathDisabled(Plugin::Path::Dp4aPerformance," in pl_cpp
assert "Network path is checked when frame generation starts." in pl_cpp

# v17r114 (V0): DP4A Performance path on native Vulkan + conservative Vulkan Fallback
vr_cpp = Path("$root/src/vulkan/VulkanRuntime.cpp").read_text()
xvk_h = Path("$root/src/vulkan/xvk.h").read_text()
xvk_dev = Path("$root/src/vulkan/xvk_device.cpp").read_text()
assert "VulkanDp4aPerfReady(" in pl_h and "VulkanDp4aPerfState" in pl_h and "vulkanDp4aPerfState" in pl_h
assert "Plugin::vulkanDp4aPerfState.load(" in pl_cpp
assert '"fallback {},' in vr_cpp and "dp4a_fallback" not in vr_cpp
assert "bool HasFlowUpProgram(ID3D12Device* device) noexcept;" in xvk_h
assert "bool HasFlowUpProgram(ID3D12Device* device) noexcept" in xvk_dev
assert "Plugin::VulkanDp4aPerfReady(" in vr_cpp
assert "xefg_dp4a_perf::ResolveDp4aFeatures(" in vr_cpp
assert 'dp4a_performance {}' in vr_cpp and 'FormatDp4aPerfLogFields(' in vr_cpp and 'FormatFallbackLogFields(' in vr_cpp
assert "/*dp4aPerfReady=*/false" not in vr_cpp

# v17r116 (V2): xvk raw SPIR-V kernel pipeline + root SRV/UAV/CBV + manifest loader + DotSupport + self-test
xvk_int = Path("$root/src/vulkan/xvk_internal.h").read_text()
xvk_pipe = Path("$root/src/vulkan/xvk_pipeline.cpp").read_text()
xvk_prog = Path("$root/src/vulkan/xvk_programs.cpp").read_text()
xvk_cmd = Path("$root/src/vulkan/xvk_commandlist.cpp").read_text()
vk_host = Path("$root/src/vulkan/VulkanHost.cpp").read_text()
assert Path("$root/src/vulkan/VulkanDp4aPolicy.h").is_file()
assert "DotSupport(" in xvk_h and "subgroupSizeControlEnabled" in xvk_h
assert "InitKernel(" in xvk_int and "struct BoundRoot" in xvk_int and "rootVa_" in xvk_int
assert "XVK_UNIMPLEMENTED_VOID" not in xvk_int.split("SetComputeRootConstantBufferView")[1].split("SetGraphicsRootConstantBufferView")[0]
assert "XVK_UNIMPLEMENTED_VOID" not in xvk_int.split("SetComputeRootShaderResourceView")[1].split("SetGraphicsRootShaderResourceView")[0]
assert "XVK_UNIMPLEMENTED_VOID" not in xvk_int.split("SetComputeRootUnorderedAccessView")[1].split("SetGraphicsRootUnorderedAccessView")[0]
assert "PipelineState::InitKernel(" in xvk_pipe and "VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT" in xvk_pipe
assert "VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO" in xvk_pipe
assert "LoadDp4aManifest()" in xvk_prog and "dp4a_manifest.json" in xvk_prog
assert "SetComputeRootShaderResourceView(" in xvk_cmd and "SetComputeRootUnorderedAccessView(" in xvk_cmd
assert "CheckRootOffsetAlignment(" in xvk_cmd and "NoteWrite()" in xvk_cmd
assert "IsRawSpirvBytecode(" in xvk_dev and "vk_dot_kernel" in xvk_dev and "RunDotSelfTestSync(" in xvk_dev
assert "wantSubgroupControl" in vk_host
# A Log("stage {json}") literal whose inner quotes lost their backslashes compiles nowhere (MSVC only builds these files)
import glob as _glob, re as _re
_bad = []
for _fn in _glob.glob("$root/src/**/*.cpp", recursive=True):
    for _i, _l in enumerate(open(_fn, encoding="utf-8", errors="replace"), 1):
        if _re.search(r'Log(::Info|::Warn)?\("[a-z0-9_]+ "[a-z_]+":', _l):
            _bad.append(f"{_fn}:{_i}")
assert not _bad, "unescaped JSON quotes in log literal: " + ", ".join(_bad[:5])

# v17r117 (C1a): MFG direct-write to game output at frameIndex == 1
fg_h = Path("$root/src/FrameGenerator.h").read_text()
fg_cpp = Path("$root/src/FrameGenerator.cpp").read_text()
vp_h = Path("$root/src/vulkan/VulkanPolicy.h").read_text()
mc_h = Path("$root/src/Timing/MfgCopiesPolicy.h").read_text()
assert "mfgDirectOut0" in fg_h and "mfgDirectArray[MaxFrames]" in fg_h and "mfgDirectPair" in fg_h
assert "ShouldUseMfgDirectFirst(" in vp_h and "ParseMfgDirectOutputEnv(" in vp_h
assert "XEFG_MFG_DIRECT_OUTPUT" in fg_cpp
assert "params.ppOutputs = context->mfgDirectArray;" in fg_cpp
assert "params.pOutputBases = context->outputBases;" in fg_cpp
assert "mfgIn.useIntelDirectBridge = useIntelDirectBridge;" in fg_cpp
assert "mfgDirectFirst={}" in fg_cpp
clear_fn = fg_cpp.split("FrameGenerator::Context::ClearMfgDirectPair()")[1].split("FrameGenerator::Context::~Context()")[0]
assert "DeferredDestroy::Add(" in clear_fn and ".Reset()" not in clear_fn, "mfgDirectOut0 must use fence-deferred release"
assert "direct_first" in mc_h and "direct_first_reason" in mc_h and "out_ptr_stable" in mc_h

# v17r119 (O0): Unified QueueHooks helper (Intel DIRECT bridge + opt-in Queue Probe)
qp_h = Path("$root/src/QueueProbePolicy.h").read_text()
qh_h = Path("$root/src/QueueHooks.h").read_text()
qh_cpp = Path("$root/src/QueueHooks.cpp").read_text()
host_cpp = Path("$root/src/host/XeFgHost.cpp").read_text()
hpw_cpp = Path("$root/src/pacing/HostPresentWait.cpp").read_text()
assert "Classify(" in qp_h and "kMaxProbeLines = 5000u" in qp_h and "kMaxProbeRealFrames = 60u" in qp_h
assert "SetExecuteBridgeHandler(" in qh_h and "HookQueueExecuteForBridge(" in qh_h
assert "QueueHooks::SetExecuteBridgeHandler(" in fg_cpp
assert "QueueHooks::HookQueueExecuteForBridge(" in fg_cpp
assert "vt[kExecuteCommandListsSlot]" not in fg_cpp, "Intel bridge must use QueueHooks instead of patching vt[kExecuteCommandListsSlot] directly"
assert "XEFG_QUEUE_PROBE" in qh_cpp and "XEFG_QUEUE_PROBE_FRAMES" in qh_cpp
assert "thread_local bool tInsideHook" in qh_cpp
assert "EnsureFenceHooked(" in qh_cpp and "UninstallProbeHooks(" in qh_cpp
assert "if (!s.bridgeActive.load(" in qh_cpp, "unhooking probe must preserve Intel bridge ExecuteCommandLists hook"
assert "QueueHooks::EnsureProbeInstalled(" in fg_cpp and "QueueHooks::ScopedEvalProbe" in fg_cpp
assert "QueueHooks::EnsureProbeInstalled(" in host_cpp and "QueueHooks::OnEvalStart(" in host_cpp and "QueueHooks::OnEvalEnd(" in host_cpp
assert "QueueHooks::OnPresent(" in hpw_cpp

# From 3x on Direct3D 12 XeFG doesn't get the game's picture (MfgOutputsPolicy.h), over vkd3d-proton it does as before
fg_flat = re.sub(r"\s+", " ", fg_cpp)
assert "if (!vkd3dInterop) mfgIn.defaultEnabled = Plugin::options.mfgDirectOutput.load(std::memory_order_relaxed);" in fg_flat
assert "std::atomic_bool mfgDirectOutput = false;" in Path("$root/src/Plugin.h").read_text() and "std::atomic_bool composeIntoOutput = true;" in Path("$root/src/Plugin.h").read_text()
assert "src" + chr(92) + "Timing" + chr(92) + "MfgOutputsPolicy.h" in Path("$root/dlssg-to-xefg.vcxproj").read_text()
# A frame only counts as written where this mod's composition has been recorded, and the game's picture is only offered for one Execute
od_cpp = Path("$root/src/MfgPort/OpticalD3d12.cpp").read_text()
assert od_cpp.count("gOffered.written = true;") == 1 and od_cpp.index("gOffered.written = true;") > od_cpp.index("cb.dispatch(list, act.composeArgs.x")
assert "composedIntoOutput = guardCtx.wroteGameOutput && res == XEFGD_RESULT_SUCCESS;" in fg_cpp
# The later frames of a pair that isn't one show the game's newest frame: they left an old picture in the game's
dropped = fg_cpp.split("game_reads_done::LaterEvalAction::DropLeaveOutput)")[1].split("return NGX_SUCCESS;")[0]
assert "Copy(cmdList, to, OutputState, shown->backbuffer.Get(), XeFGInputState);" in dropped and "show(output)" in dropped

# v17r120 (Step 1): GameReadsDonePolicy + OptiScaler.DLSSG.InputsCaptured
grd_h = Path("$root/src/GameReadsDonePolicy.h").read_text()
vcx_text = Path("$root/dlssg-to-xefg.vcxproj").read_text()
assert "src" + chr(92) + "GameReadsDonePolicy.h" in vcx_text
for _inc in ("NGX.h", "d3d12.h", "vulkan"):
    assert _inc.lower() not in grd_h.lower(), f"GameReadsDonePolicy.h must not depend on {_inc}"
assert "namespace game_reads_done" in grd_h and "Decision Decide(" in grd_h and "ResolveLaterEval(" in grd_h
assert "game_reads_done" in grd_h and "game_reads_done_summary" in grd_h
assert "game_reads_done" in mc_h

eval_body = fg_cpp.split("NGXResult FrameGenerator::Evaluate(")[1].split("\n}\n")[0]
assert eval_body.count("RealSourceForLaterEval(") == 3, f"expected 3 RealSourceForLaterEval calls in Evaluate, got {eval_body.count('RealSourceForLaterEval(')}"
after_capture = eval_body.split("CaptureRealFrame(cmdList, params, captureList")[1]
assert "Copy(cmdList, output, OutputState, backbuffer, BackbufferState)" not in after_capture, "no raw backbuffer Copy allowed after CaptureRealFrame"
assert "Copy(cmdList, outputReal, OutputState, backbuffer, BackbufferState)" not in eval_body, "R1 must use RealSourceForLaterEval"
assert "const_cast<NGXParameter&>(params).Set(\"OptiScaler.DLSSG.InputsCaptured\"" in eval_body
assert "// NGX param map is writable; upstream writes InputsCaptured the same way" in eval_body

# v17r121 (O0b): HostReadsDonePolicy + host TagFrameResource validity telemetry
hrd_h = Path("$root/src/host/HostReadsDonePolicy.h").read_text()
assert "src" + chr(92) + "host" + chr(92) + "HostReadsDonePolicy.h" in vcx_text
for _inc in ("d3d12", "xefg", "ngx"):
    assert _inc not in hrd_h.lower(), f"HostReadsDonePolicy.h must not depend on {_inc}"
assert "namespace host_reads_done" in hrd_h and "Decision Decide(" in hrd_h and "ValiditySummary(" in hrd_h
assert "host_reads_done" in hrd_h
assert "tag_validity" in qp_h
assert "static_assert(sizeof(xefg_swapchain_d3d12_resource_data_t) == 40)" in host_cpp
assert "static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, validity) == 4)" in host_cpp
detour_tag = host_cpp.split("Detour_D3D12TagFrameResource(")[1].split("\n}\n")[0]
export_tag = host_cpp.split("xefgSwapChainD3D12TagFrameResource(")[1].split("\n}\n")[0]
assert "RecordHostTagFrameResource(pResourceData);" in detour_tag
assert "RecordHostTagFrameResource(pResourceData);" in export_tag
assert "SetHostProbeSummaryCallback(&OnHostProbeSummaryFinish)" in host_cpp
assert "ResetHostReadsDoneState();" in host_cpp

# v17r122c (Step 3): init_timing single structured log line
it_h = Path("$root/src/InitTimingPolicy.h").read_text()
assert "src" + chr(92) + "InitTimingPolicy.h" in vcx_text
for _inc in ("windows.h", "d3d12.h", "ngx.h"):
    assert _inc not in it_h.lower(), f"InitTimingPolicy.h must not depend on {_inc}"
assert "namespace init_timing" in it_h and "FormatInitTimingJson(" in it_h and "ComputeOtherMs(" in it_h
init_timing_sites = [
    str(p) for p in Path("$root/src").rglob("*.cpp")
    for line in p.read_text(errors="ignore").splitlines()
    if 'Log::Info("init_timing' in line
]
assert len(init_timing_sites) == 1, f"expected exactly 1 init_timing log site in src/, got {len(init_timing_sites)}: {init_timing_sites}"
assert 'Log::Info("init_timing {}", init_timing::FormatInitTimingJson(' in fg_cpp

# v17r122a (Step 1): Precompiled HUD shaders generator + CI wiring + runtime fallback
hsc_h = Path("$root/src/HudShaderCache.h").read_text()
assert "src" + chr(92) + "HudShaderCache.h" in vcx_text
assert chr(36) + "(ProjectDir)obj" + chr(92) + "generated" in vcx_text
assert "XefgRequirePrecompiledHud" in vcx_text and "XEFG_REQUIRE_PRECOMPILED_HUD=1" in vcx_text
assert "XEFG_REQUIRE_PRECOMPILED_HUD" in hsc_h and "#    error" in hsc_h
_wft = Path("$root/.github/workflows/build.yml").read_text()
assert "python tools/BuildHudShaders.py" in _wft, "build.yml missing BuildHudShaders.py step"
assert '"-p:XefgRequirePrecompiledHud=1"' in _wft, "build.yml missing XefgRequirePrecompiledHud=1"
hud_cpp = Path("$root/src/HudTierPass.cpp").read_text()
bs = chr(92)
assert f'hud_shaders {{{{{bs}"precompiled{bs}":{{}},{bs}"fallback{bs}":{{}}}}}}' in hud_cpp
assert f'hud_shader {{{{{bs}"entry{bs}":{bs}"{{}}{bs}",{bs}"source{bs}":{bs}"fallback{bs}",{bs}"reason{bs}":{bs}"{{}}{bs}"}}}}' in hud_cpp
assert f'hud_shader {{{{{bs}"entry{bs}":{bs}"main{bs}",{bs}"source{bs}":{bs}"fallback{bs}",{bs}"reason{bs}":{bs}"{{}}{bs}"}}}}' in fg_cpp

# v17r122b (Step 2): Defer NVIDIA SM 6.10 LinAlg K32 when CUDA is active
vp_h = Path("$root/src/vulkan/VulkanPolicy.h").read_text()
wm_h = Path("$root/src/MfgPort/Wmma/wmma_route.h").read_text()
wm_cpp = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
assert "ShouldDeferNvidiaLinAlg(" in vp_h and "NvidiaLinAlgDeferredMachine" in vp_h
assert "EnsureNvidiaLinAlgReady(" in wm_h and "IsNvidiaLinAlgDeferred(" in wm_h
assert "deferNvidiaLinAlg = false" in wm_h
assert "CompleteNvidiaLinAlgInitLocked(" in wm_cpp and (bs + '"deferred' + bs + '"') in wm_cpp and "cuda_active" in wm_cpp
assert 'deferredField = deferred ? ",' + bs + '"deferred' + bs + '":true" : ""' in wm_cpp
assert "VulkanPolicy::ShouldDeferNvidiaLinAlg(" in fg_cpp
assert "EnsureNvidiaLinAlgReadyTimed(" in fg_cpp
assert "FrameGenerator::RecordWmmaDeferredTicks(" in fg_cpp
assert f'wmma_route {{{{{bs}"state{bs}":{bs}"unavailable{bs}",{bs}"reason{bs}":{bs}"deferred_selftest_failed{bs}"}}}}' in fg_cpp
# review: SetEnabled(true) refuses while deferred, host mode finishes the deferred init, no-defer keeps old behaviour
assert "deferred_not_ready" in wm_cpp
assert "xefg_wmma::EnsureNvidiaLinAlgReady(device)" in Path("$root/src/host/XeFgHost.cpp").read_text()
assert "return xefg_wmma::Supported();" not in fg_cpp.split("EnsureNvidiaLinAlgReadyTimed(")[1].split("\n}\n")[0]

# v17r123: dlssg_idle diagnostic log when NGX Init succeeded without DLSS-G CreateFeature
idle_h = Path("$root/src/DlssgIdlePolicy.h").read_text()
assert "src" + bs + "DlssgIdlePolicy.h" in vcx_text
for _inc in ("windows.h", "d3d12.h", "ngx.h"):
    assert _inc not in idle_h.lower(), f"DlssgIdlePolicy.h must not depend on {_inc}"
assert "namespace dlssg_idle" in idle_h and "DueCheckpoint(" in idle_h and "ShouldLogAtExit(" in idle_h and "FormatJson(" in idle_h
timer_idle_sites = [
    f"{p}:{i+1}" for p in Path("$root/src").rglob("*.cpp")
    for i, line in enumerate(p.read_text(errors="ignore").splitlines())
    if '"dlssg_idle {}"' in line and '"timer"' in line
]
exit_idle_sites = [
    f"{p}:{i+1}" for p in Path("$root/src").rglob("*.cpp")
    for i, line in enumerate(p.read_text(errors="ignore").splitlines())
    if '"dlssg_idle {}"' in line and '"exit"' in line
]
assert len(timer_idle_sites) == 1, f"expected 1 dlssg_idle timer log site, got {timer_idle_sites}"
assert len(exit_idle_sites) == 1, f"expected 1 dlssg_idle exit log site, got {exit_idle_sites}"
log_cpp = Path("$root/src/Log.cpp").read_text()
exp_cpp = Path("$root/src/Exports.cpp").read_text()
# Waiting is allowed only behind waitCallbacks, which only Log::ShutdownDlssgIdleTimer (NGX Shutdown) passes as true;
# the exit path (~LogSession, DllMain) must not wait.
assert log_cpp.count("WaitForThreadpoolTimerCallbacks") == 1 and "if (waitCallbacks)" in log_cpp
assert "StopDlssgIdleTimer(/*waitCallbacks=*/false)" in log_cpp.split("bool ConsumeDlssgIdleExit")[1].split("\n\t}\n")[0]
assert log_cpp.count("StopDlssgIdleTimer(/*waitCallbacks=*/true)") == 1
assert "StopDlssgIdleTimer(/*waitCallbacks=*/true)" in log_cpp.split("void Log::ShutdownDlssgIdleTimer()")[1].split("\n}\n")[0]
assert "NotifyDlssgIdleInit()" in exp_cpp and "NotifyDlssgIdleFeatureCreated()" in exp_cpp and "ShutdownDlssgIdleTimer()" in exp_cpp
assert "NotifyDlssgIdleHostActive()" in Path("$root/src/host/XeFgHost.cpp").read_text()

# v17r124a: fallback log directory via single Log::ResolveLogDir resolver
ld_h = Path("$root/src/LogDirPolicy.h").read_text()
loader_vcx = Path("$root/dlssg-to-xefg-loader.vcxproj").read_text()
early_cpp = Path("$root/src/loader/EarlyLoader.cpp").read_text()
assert "src" + bs + "LogDirPolicy.h" in vcx_text
assert "src" + bs + "LogDirPolicy.h" in loader_vcx
assert "ChooseLogDir(" in ld_h and "ResolveLogDir(" in ld_h and "SHGetKnownFolderPath" in ld_h and "SHCreateDirectoryExW" in ld_h
assert 'replace_extension(L".log")' not in log_cpp, "Log.cpp must not compose .log path outside ResolveLogDir"
assert 'replace_extension(L".session")' not in log_cpp, "Log.cpp must not compose .session path outside ResolveLogDir"
assert 'replace_extension(L".log")' not in early_cpp, "EarlyLoader.cpp must not compose .log path outside ResolveLogDir"
assert 'replace_extension(L".session")' not in early_cpp, "EarlyLoader.cpp must not compose .session path outside ResolveLogDir"
assert "Log::ResolveLogDir(" in log_cpp and "Log::ResolveLogDir(" in early_cpp
assert 'log_dir {}' in log_cpp and '"log_dir"' in Path("$root/src/OptiLogMirror.h").read_text()

# v17r124b: debug-only bridge queue stall & CloseFail injection (off by default, env-gated, v17r123 timer teardown)
bftp_h = Path("$root/src/BridgeFaultTestPolicy.h").read_text()
bft_h = Path("$root/src/BridgeFaultTest.h").read_text()
wmma_vk_cpp = Path("$root/src/vulkan/D3D12VulkanWmma.cpp").read_text()
assert "src" + bs + "BridgeFaultTestPolicy.h" in vcx_text and "src" + bs + "BridgeFaultTest.h" in vcx_text
for _inc in ("windows.h", "d3d12.h", "ngx.h"):
    assert _inc not in bftp_h.lower(), f"BridgeFaultTestPolicy.h must not depend on {_inc}"
for _env in ("XEFG_TEST_BRIDGE_STALL_MS", "XEFG_TEST_BRIDGE_STALL_KIND", "XEFG_TEST_BRIDGE_STALL_AT", "XEFG_TEST_CLOSEFAIL"):
    assert _env in bft_h, f"BridgeFaultTest.h missing {_env}"
assert "kMaxStallMs = 5000u" in bftp_h and "kDefaultStallAt = 600u" in bftp_h
assert 'Log::Info("test_stall {}"' in bft_h
assert bft_h.count("WaitForThreadpoolTimerCallbacks") == 1 and "if (waitCallbacks)" in bft_h
assert "BridgeFaultTest::Shutdown(/*waitCallbacks=*/true)" in exp_cpp
assert "BridgeFaultTest::Shutdown(/*waitCallbacks=*/false)" in log_cpp
assert "if (!bridge_fault_test::IsStallEnabled(rt.config, kind))" in bft_h
assert "if (rt.config.closeFailAt == 0u" in bft_h
assert "BridgeFaultTest::MaybeInjectQueueStall(bridge_fault_test::Kind::Intel" in fg_cpp
assert "BridgeFaultTest::MaybeInjectQueueStall(bridge_fault_test::Kind::Wmma" in wmma_vk_cpp
assert "TestCloseFail" in fg_cpp and "TestCloseFail" in wmma_vk_cpp

# v17r124c: xvk Fence::SetEventOnCompletion(value, nullptr) keeps 10x1s wait cap and registers xvk_sync_wait
xvk_q_cpp = Path("$root/src/vulkan/xvk_queue.cpp").read_text()
sw_h = Path("$root/src/StallWatchdog.h").read_text()
assert "ClearGpuWait(" in sw_h
sync_wait_body = xvk_q_cpp.split("HRESULT STDMETHODCALLTYPE Fence::SetEventOnCompletion")[1].split("HRESULT STDMETHODCALLTYPE Fence::Signal")[0]
assert "constexpr uint64_t kStepNs = 1'000'000'000ull;" in sync_wait_body
assert "for (int attempt = 0; attempt < 10; ++attempt)" in sync_wait_body
assert 'StallWatchdog::RecordGpuWait("xvk_sync_wait", this, value);' in sync_wait_body
assert 'StallWatchdog::ClearGpuWait("xvk_sync_wait", fence, value);' in sync_wait_body
assert 'stalled >1s (' in sync_wait_body and bs + '"site' + bs + '":' + bs + '"xvk_sync_wait' + bs + '"' in sync_wait_body

# v17r127: warp probe B2 (per-axis latch + 2-slot Normal/Aim scales, K=3 acc removed)
for tok in ("kFrameGapMs = 100ull", "trusted_yaw", "trusted_pitch",
            "perunit_freeze_ms_yaw", "perunit_freeze_ms_pitch",
            "mode_yaw", "latch_yaw_ok", "kWarpLatchMaxRad = 0.035",
            "kLatchMaxFreezeMs = 2000ull", "EvaluateAxisLatch("):
    assert tok in wpp, f"missing v17r127 token: {tok}"
assert "acc_trusted" not in wpp, "v17r127 must remove K=3 acc_trusted fields"

# v17r126: XEFG_VK_PACING=force yields to hardware metering; unused pacing helpers removed
vh_v126 = Path("$root/src/vulkan/VulkanHost.cpp").read_text()
assert bs + '"hw_metering_active' + bs + '"' in vh_v126, "VulkanHost.cpp must log hw_metering_active when Force yields to hardware metering"
assert "VulkanPolicy::ResolveCpuPacer(" in vh_v126, "VulkanHost.cpp must delegate PacingActive decision to VulkanPolicy::ResolveCpuPacer"
assert not (Path("$root/src/pacing/CadenceClock.h")).exists(), "CadenceClock.h must be removed"

# v17r128: QueueProbe installs on unwrapped native device at CreateFeature (not Evaluate) with StallWatchdog guard
fg_v128 = Path("$root/src/FrameGenerator.cpp").read_text()
qh_v128 = Path("$root/src/QueueHooks.cpp").read_text()
sw_v128 = Path("$root/src/StallWatchdog.h").read_text()
eval_v128 = fg_v128.split("NGXResult FrameGenerator::Evaluate(")[1].split("\n}\n")[0]
ctor_v128 = fg_v128.split("FrameGenerator::FrameGenerator(")[1].split("\n}\n")[0]
assert "QueueHooks::EnsureProbeInstalled(" not in eval_v128, "EnsureProbeInstalled must not be called inside FrameGenerator::Evaluate"
assert "QueueHooks::EnsureProbeInstalled(" in ctor_v128, "EnsureProbeInstalled must be called during FrameGenerator construction (CreateFeature)"
assert "QueueProbePolicy::RunProbeDeviceInstall(" in qh_v128, "QueueHooks.cpp must route probe install through RunProbeDeviceInstall"
assert "QueueProbePolicy::FormatInstallingJson(" in qh_v128, "QueueHooks.cpp must log installing state before CreateCommandQueue"
assert "StallWatchdog::ScopedQueueProbeInstall" in qh_v128, "QueueHooks.cpp must guard CreateCommandQueue with StallWatchdog"
assert "tryPatchDevice(device);" not in qh_v128, "QueueHooks.cpp must not call tryPatchDevice directly on wrapped device"
assert "kQueueProbeInstallStallMs = 1000u" in sw_v128 and "queue_probe_install" in sw_v128, "StallWatchdog.h must define 1s queue_probe_install stall stage"

# v17r129: QueueProbe a_b_per_eval_serial classifier + per-eval fence telemetry
qpp_v129 = Path("$root/src/QueueProbePolicy.h").read_text()
bat_v129 = Path("$root/tools/xefg_queue_probe_test.bat").read_text()
for tok in ("ABPerEvalSerial", "a_b_per_eval_serial", "bPerEval", "b_per_eval",
            "fgEvalExecs", "bSignalsPerEval", "bGameWaitsPerEval", "bCpuWaitsPerEval", "eval_sync"):
    assert tok in qpp_v129, f"missing v17r129 QueueProbePolicy token: {tok}"
assert "a_b_per_eval_serial" in bat_v129 and "b_per_eval" in bat_v129, "xefg_queue_probe_test.bat must parse a_b_per_eval_serial and b_per_eval"

# O1a: D3D12 host queue overlap (on by default on host and DLSS-G, 7 arm conditions, native fence F, lifetime mirror, v17r123 exit rule)
op_o1a = Path("$root/src/OverlapPolicy.h").read_text()
qh_o1a = Path("$root/src/QueueHooks.cpp").read_text()
ph_o1a = Path("$root/src/Plugin.h").read_text()
pc_o1a = Path("$root/src/Plugin.cpp").read_text()
xh_o1a = Path("$root/src/host/XeFgHost.cpp").read_text()
ex_o1a = Path("$root/src/Exports.cpp").read_text()
lg_o1a = Path("$root/src/Log.cpp").read_text()
nt_o1a = Path("$root/NOTICE.md").read_text()
fg_o1a = Path("$root/src/FrameGenerator.cpp").read_text()
assert "std::atomic_int32_t overlapDlssgOverride = -1;" in ph_o1a, "Plugin.h must default overlapDlssgOverride to -1"
assert 'getBoolSetting("Overlap", true) ? 2 : 0' in pc_o1a and 'getIntSetting("Overlap"' in pc_o1a, "Plugin.cpp must support Overlap=0/1/2 and bool fallback defaulting to overlap on for both routes"
assert "std::atomic_int32_t overlapMode = 2;" in ph_o1a, "overlap must be on by default on the host and DLSS-G routes"
assert 'L"XEFG_OVERLAP_DLSSG"' in pc_o1a and 'L"XEFG_OVERLAP_DLSSG"' in qh_o1a, "XEFG_OVERLAP_DLSSG separate flag must be wired in Plugin.cpp and QueueHooks.cpp"
assert "b_not_on_fgq" in op_o1a and "value_mismatch" in op_o1a, "OverlapPolicy.h must enforce all 7 arm conditions"
assert "ShouldRewriteGameWaitB()" in qh_o1a, "QueueHooks.cpp must only rewrite Wait fence when armed"
assert "single_overlay::native::Unwrap<ID3D12Device>" in qh_o1a and "CreateFence(initVal" in qh_o1a, "QueueHooks.cpp must create fence F on unwrapped native device initialized to B->GetCompletedValue()"
assert "SetEventOnCompletion" in qh_o1a and "GetDeviceRemovedReason()" in qh_o1a, "QueueHooks.cpp mirror thread must use SetEventOnCompletion with TDR poll"
assert "inputsCaptured" in qh_o1a and "IsHostReadsDoneEligible()" in xh_o1a, "O1a must verify InputsCaptured before early release"
assert "QueueHooks::ShutdownOverlap(/*waitThread=*/true);" in ex_o1a, "Exports.cpp NVSDK_NGX_D3D12_Shutdown must join overlap mirror thread"
assert "QueueHooks::ShutdownOverlap(/*waitThread=*/false);" in lg_o1a, "Log.cpp ~LogSession must use non-blocking v17r123 exit rule"
assert "new ComPtr<ID3D12Fence>(std::move(fRef));" in qh_o1a, "QueueHooks.cpp must intentionally leak D3D12 objects on DllMain/process exit"
assert "Delta-FG" in nt_o1a and "FakeMichau" in nt_o1a, "NOTICE.md must credit FakeMichau and Delta-FG"
assert "maxRewrittenWait" in qh_o1a and "CallOrigFenceSignal(fRef.Get(), releaseTo)" in qh_o1a, "ShutdownOverlap must release every game Wait already redirected to F before the mirror stops"
assert "clearLatch" in qh_o1a and "hazardDisarm" in qh_o1a, "a clean shutdown must clear the overlap crash latch unless a device-removed or stall disarm happened"
assert "registeredTarget" in qh_o1a, "the mirror thread must not re-register SetEventOnCompletion on every 500 ms timeout"
assert r'\"host\":%s' in op_o1a, "OverlapPolicy JSON formatters must emit host:true/false"
assert 'QueueHooks::ShutdownOverlap(!Log::IsProcessShuttingDown());' in fg_o1a, "~FrameGenerator must follow v17r123 exit rule via !Log::IsProcessShuttingDown()"
assert 'QueueHooks::NotifyOverlapDisarm("interp_disabled");' in fg_o1a, "DLSS-G path must disarm overlap when EnableInterp turns off"
assert 'QueueHooks::NotifyOverlapDisarm("factor_changed");' in fg_o1a, "DLSS-G path must disarm overlap when MultiFrameCount changes"
assert 'QueueHooks::NotifyOverlapSkipPair();' in fg_o1a, "DLSS-G path must skip the pair (not disarm) on a history reset"
assert 'NotifyOverlapDisarm("fg_reset")' not in fg_o1a, "a history reset must not disarm overlap for the whole session"
assert 'QueueHooks::SetEvalInputsCaptured(cmdList,' in fg_o1a, "DLSS-G path must propagate game_reads_done inputsCaptured into QueueHooks"
# P0: OptiScaler.DLSSG.CaptureList (D3D12 only; vkd3d interop never records into it), 3-slot frame ring, and O1a DLSS-G yield
fgh_p0 = Path("$root/src/FrameGenerator.h").read_text()
htph_p0 = Path("$root/src/HudTierPass.h").read_text()
htpc_p0 = Path("$root/src/HudTierPass.cpp").read_text()
assert 'params->Set("OptiScaler.DLSSG.SupportsCaptureList", 1);' in ex_o1a, "Exports.cpp must advertise OptiScaler.DLSSG.SupportsCaptureList = 1"
# A frame that is written after the list it was asked for on: each of the ways has to say so, and the one that asked is told
assert fg_o1a.count("outputsLater = true;") == fg_o1a.count("D3D12VulkanWmma::ScheduleBatch(") + fg_o1a.count("D3D12VulkanWmma::AppendOutputCopy(") + fg_o1a.count("IntelDirectBridge::Schedule("), "FrameGenerator.cpp: a late writer that doesn't say so"
assert 'params->Set("OptiScaler.DLSSG.OutputsWrittenLater", later ? 1u : 0u);' in ex_o1a, "Exports.cpp must answer OptiScaler.DLSSG.OutputsWrittenLater"
assert "Frame frames[kFrameSlots];" in fgh_p0 and "Frame frames[2];" not in fgh_p0, "FrameGenerator.h must use 3-slot Frame frames[kFrameSlots]"
assert "context->current ^ 1" not in fg_o1a and "context->current ^= 1" not in fg_o1a and "1u - context->current" not in fg_o1a, "FrameGenerator.cpp must have no 2-slot frame indexing left"
assert '"OptiScaler.DLSSG.CaptureList"' in fg_o1a and '"OptiScaler.DLSSG.CaptureListUsed"' in fg_o1a, "FrameGenerator.cpp must read CaptureList and report CaptureListUsed"
assert "QueueHooks::NotifyOptiScalerCaptureList();" in fg_o1a, "FrameGenerator.cpp must yield O1a DLSS-G when OptiScaler provides CaptureList"
assert "ID3D12GraphicsCommandList* captureList = (!vkd3dInterop && game_reads_done::ShouldUseCaptureList(" in fg_o1a, "vkd3d interop must never record into OptiScaler's capture list (it belongs to vkd3d-proton's device)"
assert "PrepareCapture(device.Get(), copyCmdList, backbuffer" in fg_o1a and "FlushCaptureCopies(copyCmdList," in fg_o1a, "CaptureRealFrame must record game-resource copies on copyCmdList"
assert "ResampleDepthToMvSize(copyCmdList," in fg_o1a and "CaptureHalf(copyCmdList," in fg_o1a, "CaptureRealFrame must record depth resample and CaptureHalf on copyCmdList"
assert "RecordMvEdgeFix(copyCmdList," in fg_o1a and "RecordUnjitterMotionVectors(copyCmdList," in fg_o1a, "CaptureRealFrame must record MV passes that read game mvecs on copyCmdList"
assert "kToneMatchFrameSlots = 3u;" in htph_p0 and "frameSlot & 1u" not in htpc_p0, "HudTierPass must use 3-slot toneMatchOutput_ ring matching FrameGenerator"
assert "void NotifyOptiScalerCaptureList()" in qh_o1a and '"optiscaler_overlap"' in qh_o1a, "QueueHooks.cpp must implement NotifyOptiScalerCaptureList yielding DLSS-G with optiscaler_overlap"
# The dot product port's convs on DX12: upstream's tables have their own order of rows, and ConvKind another. Indexed with ConvKind
# itself, both flow nets ran each other's kernels from v17r72 on
np = Path("$root/src/MfgPort/Dp4aNetworkPort.cpp").read_text()
rows = re.search(r"// \[subgroups of 32, of 64\]\[([\w, ]+)\]", Path("$root/src/MfgPort/Dp4aShaders/PortDotDxil.h").read_text()).group(1).split(", ")
fn = np[np.index("constexpr uint32_t UpstreamConvRow("):]
got = dict(re.findall(r"case ConvKind::(\w+): return (\d)u;", fn[:fn.index("\n}\n")]))
assert {k: int(v) for k, v in got.items()} == {name: i for i, name in enumerate(rows)}, "UpstreamConvRow doesn't match PortDotDxil.h"
assert "PortDotDxilConvs[gPort.dotTable][UpstreamConvRow(kind)][sizeClass]" in np and "PortDotDxilConvs[gPort.dotTable][static_cast" not in np
assert np.count("static_assert(PortDotDxilConvs[0]") == 1

# O1b: the wait for the game's frame before the last. The mark signals after the redirected Wait and never waits there; the wait comes
# before a submit, with no lock held; its fence never goes through the hooks and starts after the crash latch is on disk
qh_o1b = Path("$root/src/QueueHooks.cpp").read_text()
wait_hook = qh_o1b[qh_o1b.index("HRESULT STDMETHODCALLTYPE HookQueueWait(\n\t\tID3D12CommandQueue* self, ID3D12Fence* pFence, UINT64 value)\n\t{"):]
wait_hook = wait_hook[:wait_hook.index("\n\t}\n")]
assert "WaitForSingleObject" not in wait_hook and "PacerBeforeSubmit" not in wait_hook, "O1b: HookQueueWait must not wait, Streamline may hold its present lock"
assert wait_hook.index("orig(self, waitFence, value)") < wait_hook.index("PacerMark(self);"), "O1b: P is signalled after the redirected Wait"
mark = qh_o1b[qh_o1b.index("void PacerMark("):qh_o1b.index("struct ThreadEvent")]
assert "WaitFor" not in mark, "O1b: the mark must not wait"
sig = mark.index("CallOrigQueueSignal(gameQueue")
assert "\n\t\t}\n\t\tif (mark.signal" in mark[:sig], "O1b: P is signalled with the pacer's lock released"
submit = qh_o1b[qh_o1b.index("void PacerBeforeSubmit("):qh_o1b.index("void PacerStop()")]
assert "\n\t\t}\n\t\tif (submit.action == OverlapPacerPolicy::SubmitAction::Wait)\n" in submit, "O1b: the wait must hold no lock"
exec_hook = qh_o1b[qh_o1b.index("ExecuteCommandListsFn orig = s.execHook.Resolve(self);"):]
exec_hook = exec_hook[:exec_hook.index("\n\t}\n\n\tHRESULT STDMETHODCALLTYPE HookQueueSignal(")]
assert exec_hook.index("PacerBeforeSubmit(") < exec_hook.index("forwardedByBridge = bridge("), "O1b: wait before the submit goes on"
assert exec_hook.index("WriteOverlapCrashLatch(latchCopy);") < exec_hook.index("ov.earlyReleases.fetch_add("), "O1b: starts after the crash latch is on disk"
shut = qh_o1b[qh_o1b.index("void ShutdownOverlap(bool waitThread) noexcept"):]
assert shut.index("pc.pacer.Stop();") < shut.index("SetEvent(stopEv)") and "new ComPtr<ID3D12Fence>(std::move(pacerFence))" in shut, "O1b: stop the pacing first and keep P, a Signal of it may still be queued"
# A window that closed at 2x is no verdict on 3x: the hooks stay and more frames start another one
fin = qh_o1b[qh_o1b.index("void FinishWindowAndLog("):]
fin = fin[:fin.index("if (State().probeVerbose")]
assert "UninstallProbeHooks(/*keepForOverlap=*/overlapArmed || relearn);" in fin and fin.index("UninstallProbeHooks(") < fin.index("relearnAt3x.store(relearn"), "O1a: learn again at 3x"
assert "summary.knownGameQ = State().knownGameQueue" in fin, "O1a: the host's word on the game's queue has to reach DecideArm"
ph_o1b = Path("$root/src/Plugin.h").read_text()
pc_o1b = Path("$root/src/Plugin.cpp").read_text()
assert "std::atomic_bool overlapPacing = false;" in ph_o1b and '"OverlapPacing", "RewrittenWarp"' in pc_o1b and "Plugin::options.overlapPacing = false;" in pc_o1b, "O1b: off by default, in kAllKeys and in Reset Defaults"
assert '{ "OverlapPacing", "XEFG_OVERLAP_PACING", 0, 0, 0, 0,' in Path("$root/src/PerfOptions.h").read_text(), "O1b: in none of the menu's three buttons before a test in a game"
# P1 (cde463f): CalledFrom & 32-frame stack walk for PSO and RootSignature hooks
ut_p1 = Path("$root/src/Util.h").read_text()
cr_p1 = Path("$root/src/MfgPort/Cuda/cuda_route.cpp").read_text()
cp_p1 = Path("$root/src/MfgPort/Cuda/CudaPolicy.h").read_text()
assert "kCalledFromMaxFrames = 32u;" in ut_p1, "Util.h CalledFrom must walk up to 32 stack frames"
assert "kProviderStackWalkDepth = 32u;" in cp_p1 and "ClassifyProviderStack(" in cp_p1, "CudaPolicy.h must provide 32-frame ClassifyProviderStack"
assert "CalledFrom(provMod," not in cr_p1, "ClassifyProviderStack already walks the same 32 frames; a second CalledFrom walk only doubles the cost of every game PSO"
assert "std::array<void*, 16> frames{};" not in cr_p1, "cuda_route.cpp ClassifyProviderCall must not cap stack walk at 16 frames"
# P1b: clean tail-call pass-through for non-provider calls + DLL pin on all vtable hooks
rv_p1b = Path("$root/src/RealVendor.cpp").read_text()
vk_p1b = Path("$root/src/vulkan/D3D12VulkanWmma.cpp").read_text()
dg_p1b = Path("$root/src/MfgPort/Wmma/DispatchGraphDumper.h").read_text()
for helper in (
    "HandleCreateRootSignatureProvider",
    "HandleCreateComputePipelineStateProvider",
    "HandleCreatePipelineStateProvider",
    "HandleSetResidencyPriorityProvider",
    "HandleCreateCommandListProvider",
    "HandleCreateCommandList1Provider",
):
    assert f"XEFG_CUDA_NOINLINE HRESULT {helper}(" in cr_p1, f"cuda_route.cpp must split {helper} out of hook for tail-call pass-through"
hook_pso_body = cr_p1.split("HRESULT STDMETHODCALLTYPE HookCreateComputePipelineState(")[1].split("\n}\n")[0]
assert "ScopedPsoHookGuard" not in hook_pso_body, "HookCreateComputePipelineState must not hold RAII guard on non-provider tail-call path"
hook_stream_body = cr_p1.split("HRESULT STDMETHODCALLTYPE HookCreatePipelineState(")[1].split("\n}\n")[0]
assert "ScopedPsoHookGuard" not in hook_stream_body, "HookCreatePipelineState must not hold RAII guard on non-provider tail-call path"
assert "DescribeForXeFG(" in rv_p1b and "if (!desc || !ForXeFG(returnAddress))" in rv_p1b, "RealVendor.cpp Describe must tail-call original for non-XeFG callers"
assert "GET_MODULE_HANDLE_EX_FLAG_PIN" in vk_p1b, "D3D12VulkanWmma.cpp must pin DLL before patching queue vtable"
assert "GET_MODULE_HANDLE_EX_FLAG_PIN" in dg_p1b, "DispatchGraphDumper.h must pin DLL before patching device vtable"
assert "HandleCreateComputePipelineStateOtherLayerSized(self, desc, iid, out, caller, orig)" in cr_p1, "layer-sized pipelines from callers outside the provider must still reach Recognize for their psorefused line"
# P2 (7b98268): process-wide XeFG Init window gating + second_xefg_module wiring + outside-init skip logging
xf_p2 = Path("$root/src/XeFG.cpp").read_text()
ho_p2 = Path("$root/src/host/XeFgHost.cpp").read_text()
assert "xefg_cuda::ScopedXeFgInit createScope;" in ho_p2, "host D3D12CreateContext must count as part of this dll's XeFG Init (pipelines may be created there)"
crh_p2 = Path("$root/src/MfgPort/Cuda/cuda_route.h").read_text()
assert "inline std::atomic<uint32_t> gXeFgInitDepth{0};" in crh_p2, "gXeFgInitDepth must be one process-wide atomic, header-only so XeFG.cpp links without cuda_route.cpp (extract tools)"
assert "void BeginXeFgInit() noexcept;" not in crh_p2, "BeginXeFgInit/EndXeFgInit must stay inline: XeFgGraphProbe links XeFG.cpp without cuda_route.cpp"
assert "kPsoOutsideInit = 4" in cr_p1 and "cuda_pso_skipped" in cr_p1 and "outside_init" in cr_p1, "cuda_route.cpp must log PSOs skipped outside our mod Init window"
assert "ShouldRecognizePsoInInitWindow(" in cr_p1, "cuda_route.cpp must gate PSO recognition through ShouldRecognizePsoInInitWindow"
assert "xefg_cuda::ScopedXeFgInit initScope;" in xf_p2, "XeFG.cpp::Init must scope gXeFgInitDepth via ScopedXeFgInit"
assert "xefg_cuda::NotifySecondXeFgModule();" in ho_p2, "XeFgHost.cpp must notify cuda_route on second_xefg_module"
assert "xefg_cuda::ScopedXeFgInit initScope(hostAttached);" in ho_p2, "XeFgHost.cpp InitFromSwapChain* must scope gXeFgInitDepth only when hostAttached"
assert "xefg_cuda::ScopedXeFgInit buildScope(hostAttached);" in ho_p2, "XeFgHost.cpp Impl_D3D12BuildPipelines must scope gXeFgInitDepth only when hostAttached"
det_desc_body = ho_p2.split("xefg_swapchain_result_t Detour_D3D12InitFromSwapChainDesc(")[1].split("\n}\n")[0]
assert "!gEatBindOk.load(std::memory_order_acquire)" in det_desc_body, "Detour_D3D12InitFromSwapChainDesc must pass through when second_xefg_module / !gEatBindOk"
det_sc_body = ho_p2.split("xefg_swapchain_result_t Detour_D3D12InitFromSwapChain(")[1].split("\n}\n")[0]
assert "!gEatBindOk.load(std::memory_order_acquire)" in det_sc_body, "Detour_D3D12InitFromSwapChain must pass through when second_xefg_module / !gEatBindOk"
det_bp_body = ho_p2.split("xefg_swapchain_result_t Detour_D3D12BuildPipelines(")[1].split("\n}\n")[0]
assert "!gEatBindOk.load(std::memory_order_acquire)" in det_bp_body, "Detour_D3D12BuildPipelines must pass through when second_xefg_module / !gEatBindOk"
# C1b (FakeMichau / Delta-FG build 31): default-ON MFG direct-write + batched OutputReal capture + mid-pair sequence guard
assert "mfgIn.defaultEnabled = true;" in fg_cpp, "C1b must flip MfgDirectFirst defaultEnabled ON"
assert "ShouldBatchOutputRealWithCapture(" in vp_h and "ShouldBatchOutputRealWithCapture(" in fg_cpp
assert "ShouldInterruptMfgPair(" in vp_h and "ShouldInterruptMfgPair(" in fg_cpp
assert "D3D12_RESOURCE_BARRIER before[10]{};" in fg_cpp and "PendingCaptureCopy pendingCopies[5]{};" in fg_cpp
assert "pending[i].destinationState" in fg_cpp, "FlushCaptureCopies must use per-entry destinationState for batched OutputReal"
assert "mfgPublishedCount" in fg_h and "mfgNextIndex" in fg_h
assert "!pendingCopies[0].copyMip0Only" in fg_cpp, "batched OutputReal must require full-resource backbuffer barrier"
assert "context->mfgPairStartReset = resetFlag;" in fg_cpp and "!context->mfgPairStartReset" in fg_cpp, "only a reset that did not come with the pair's first evaluation interrupts the pair (games send Reset on every eval, or every frame)"
assert "ShouldInterruptMfgPair(frameIndex, effectiveCount,\n\t\tcontext->mfgPublishedCount, context->mfgNextIndex, midPairReset)" in fg_cpp
# P3 (upstream FakeMichau): Release(device) releases padded splat pairs before device teardown (D3D12/Host/Vulkan)
sp_p3 = Path("$root/src/MfgPort/SplatPaddedPolicy.h").read_text()
wrh_p3 = Path("$root/src/MfgPort/Wmma/wmma_route.h").read_text()
wrc_p3 = Path("$root/src/MfgPort/Wmma/wmma_route.cpp").read_text()
dp_p3 = Path("$root/src/MfgPort/Dp4aNetworkPort.cpp").read_text()
vkd_p3 = Path("$root/src/vulkan/Vkd3dInterop.cpp").read_text()
vr_p3 = Path("$root/src/vulkan/VulkanRuntime.cpp").read_text()
assert "ShouldReleasePaddedSplatEntry(" in sp_p3 and "ShouldResetPaddedSplatFailedMask(" in sp_p3
assert "void ReleasePaddedSplats(ID3D12Device* device) noexcept;" in wrh_p3
assert "std::vector<PaddedSplatPair> gPaddedSplats;" in wrc_p3
assert "SetPrivateDataInterface(kSplatPaddedOverride, nullptr)" in wrc_p3, "P3 must detach padded splat override from stockPso"
assert "ReleasePaddedSplats" not in dp_p3, "~FrameGenerator calls xefg_dp4a_port::Release on a device that lives on (another feature may already use its pairs); OnContextDestroyed prunes the orphaned pairs there"
ho_p3 = Path("$root/src/host/XeFgHost.cpp").read_text()
assert "xefg_wmma::ReleasePaddedSplats(destroyedDevice);" in ho_p3, "host route releases a device's padded splats once no context is left on it"
assert "xefg_wmma::ReleasePaddedSplats(m_xvkDevice.Get());" in vkd_p3, "Vkd3dInterop Shutdown must release padded splats before m_xvkDevice.Reset()"
assert "xefg_wmma::ReleasePaddedSplats(gDevice.d3d.Get());" in vr_p3, "VulkanRuntime Shutdown must release padded splats for gDevice.d3d"
# P4 V3: Vulkan in-frame DP4A dot kernels on xvk (Fallback stays conservative)
vdp_v3 = Path("$root/src/vulkan/VulkanDp4aPolicy.h").read_text()
dph_v3 = Path("$root/src/MfgPort/Dp4aNetworkPort.h").read_text()
xvk_h_v3 = Path("$root/src/vulkan/xvk.h").read_text()
xvk_prog_v3 = Path("$root/src/vulkan/xvk_programs.cpp").read_text()
xvk_dev_v3 = Path("$root/src/vulkan/xvk_device.cpp").read_text()
xvk_cl_v3 = Path("$root/src/vulkan/xvk_commandlist.cpp").read_text()
ct_v3 = Path("$root/tests/vulkan_runtime/copy_test.cpp").read_text()
assert "ResolveVulkanDotPortGate(" in vdp_v3 and "storage_offset_align_gt_64" in vdp_v3 and "struct VulkanDotTables" in vdp_v3
assert "vulkanTables" in dph_v3 and "readVulkanVariant" in dph_v3
assert 'r.cfg.vulkan ? "vulkan" : "d3d12"' in dp_p3
assert "bool BeginDotPort(ID3D12GraphicsCommandList* list, uint32_t waveSize, int32_t model) noexcept;" in xvk_h_v3
assert "missing_dispatch_tables" in xvk_prog_v3 and "dotTables_ = std::move(manifest.tables);" in xvk_prog_v3
assert "in.minStorageBufferOffsetAlignment = properties_.limits.minStorageBufferOffsetAlignment;" in xvk_dev_v3
assert "!xefg_dp4a_port::IsCreatingKernel()" in xvk_dev_v3 and "xefg_dp4a_port::OnPipeline(" in xvk_dev_v3
assert "ScopedDotPortCallback" in xvk_cl_v3 and "xefg_dp4a_port::OnDispatch(this, x, y, z)" in xvk_cl_v3
assert "xefg_dp4a_port::OnSetConstants(UINT(param), FallbackFlowScale::kNetRootConstantsDwords" in xvk_cl_v3
assert "VulkanDp4aPolicy::ResolveVulkanDotPortGate(" in vr_p3 and "xvk::BeginDotPort(" in vr_p3 and "xvk::EndDotPort(" in vr_p3
assert "ShouldLogDp4aDotPortProgress(" in vr_p3
assert "BeginDotPort(" in ct_v3 and "HasDotPayload(" in ct_v3
# P4 V4/V5: Vulkan DP4A runtime lifecycle (Dp4aPort crash latch/status/cached env) + dual conv+unet on-device self-test
dp_port_h = Path("$root/src/MfgPort/Dp4aPort.h").read_text()
assert "namespace UNetL10SmallTest" in vdp_v3 and "kBiasByteOffset" in vdp_v3
assert "DotSelfTestState(" in xvk_h_v3 and "DotSelfTestState(" in xvk_dev_v3
assert "UNetL10SmallTest::BuildDeterministicCase()" in xvk_dev_v3 and 'conv+unet' in xvk_dev_v3
assert "void UpdateRuntimeStatus(" in dp_port_h
assert "xefg_dp4a_perf::InitCrashLatch(" in vr_p3 and "xefg_dp4a_perf::NotifyCleanExit()" in vr_p3
assert "xefg_dp4a_perf::IsDisabledByEnv()" in vr_p3 and "xefg_dp4a_perf::IsPortDisabledByEnv()" in vr_p3
assert "xefg_dp4a_perf::IsDegradedToFallback()" in vr_p3 and "xefg_dp4a_perf::NoteExecuteOutcome(" in vr_p3
assert "xefg_dp4a_perf::UpdateRuntimeStatus(" in vr_p3
assert 'EnvironmentOff(L"XEFG_DP4A_PERF")' not in vr_p3, "VulkanRuntime must use cached IsDisabledByEnv/IsPortDisabledByEnv, not per-Execute EnvironmentOff"
PY

python3 "$root/tools/BuildHudShaders.py" --check

# std::format: a literal JSON brace in a Log:: format string must be doubled ({{) or passed via "{}".
if grep -rnE 'Log::[A-Za-z]+\("[^"]*\{\\"' "$root/src" | grep -v '{{\\"'; then
  echo "FAIL: Log:: format string has an undoubled JSON brace (consteval error on MSVC/C++20)"; exit 1
fi

python3 "$root/tests/vulkan_runtime/check_dp4a_vulkan_manifest.py"

# W1: Delta-FG rewritten warp (program 7423) on xvk/RADV
python3 - "$root" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for rel in (
    "third_party/delta_fg/DeltaWarp.comp",
    "third_party/delta_fg/DeltaWarp.inl",
    "third_party/delta_fg/DeltaWarp7423.spv",
    "third_party/delta_fg/manifest.json",
    "third_party/delta_fg/LICENSE",
    "tools/BuildDeltaWarp.py",
    "tools/VkWarpCompare.cpp",
):
    assert (root / rel).is_file(), f"missing W1 file: {rel}"

notice = (root / "NOTICE.md").read_text(encoding="utf-8")
assert "Valarck82/Delta-FG" in notice and "e8aaf00" in notice

xvk_dev = (root / "src/vulkan/xvk_device.cpp").read_text(encoding="utf-8")
assert "InitDeltaWarpOverride();" in xvk_dev
assert "RemoveOverride(VulkanPolicy::kDeltaWarpDxilSha256)" in xvk_dev
assert "pipeline_failed" in xvk_dev
assert "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES" in xvk_dev

xvk_prog = (root / "src/vulkan/xvk_programs.cpp").read_text(encoding="utf-8")
assert "InstallDeltaWarpFromDisk(" in xvk_prog
assert "RemoveOverride(" in xvk_prog

plugin = (root / "src/Plugin.cpp").read_text(encoding="utf-8")
assert "RewrittenWarp" in plugin
assert "DeltaWarpUiLabel(" in plugin
# Other AMD drivers and GPUs: opt-in, off after a reset, and latched before XeFG builds its pipelines
assert "vulkanWarpAnyAmd = false" in (root / "src/Plugin.h").read_text(encoding="utf-8")
assert "Plugin::options.vulkanWarpAnyAmd = false;" in plugin
rt_latch = (root / "src/vulkan/VulkanRuntime.cpp").read_text(encoding="utf-8")
assert rt_latch.index("ArmWarpLatch(gDevice)") < rt_latch.index('CallXeFG("CreateContext"')


# W1b: D3D12 HLSL DeltaWarp (4d0dee8a)
for rel in (
    "third_party/delta_fg/DeltaWarp.hlsl",
    "third_party/delta_fg/DeltaWarp4d0dee8a.dxil",
    "tools/D3D12WarpCompare.cpp",
):
    assert (root / rel).is_file(), f"missing W1b file: {rel}"

cr_w1b = (root / "src/MfgPort/Cuda/cuda_route.cpp").read_text(encoding="utf-8")
assert "IsTargetDeltaWarpDxil4d0dee8a" in cr_w1b
assert "ResolveDeltaWarpD3d12Gate" in cr_w1b
assert "delta_warp_d3d12" in cr_w1b
assert "pipeline_failed" in cr_w1b
assert "D3D_SHADER_MODEL_6_4" in cr_w1b
assert "GetDeltaWarpD3d12Status(" in plugin

# Assert no other D3D12 route overrides 4d0dee8a
for other_rel in (
    "src/MfgPort/Wmma/wmma_route.cpp",
    "src/MfgPort/Dp4aNetworkPort.cpp",
    "src/MfgPort/Cuda/cuda_layers.h",
    "src/MfgPort/FallbackFlowScalePolicy.h",
):
    other_path = root / other_rel
    if other_path.is_file():
        other_txt = other_path.read_text(encoding="utf-8")
        assert "4d0dee8a" not in other_txt.lower(), f"{other_rel} must not override 4d0dee8a"

# W1c: OpticalCompose + MotionMap + Quad Composition (W1c-B §8 static assertions)
for rel in (
    "src/vulkan/DeferredWindow.h",
    "tests/vulkan_runtime/deferred_window_test.cpp",
    "tools/VkComposeCompare.cpp",
    "third_party/delta_fg/DeltaWarpMotion.spv",
    "third_party/delta_fg/DeltaMotionMap.spv",
    "third_party/delta_fg/DeltaWarpMap.spv",
    "third_party/delta_fg/DeltaWarpMapHdr.spv",
    "third_party/delta_fg/DeltaCompose.spv",
    "third_party/delta_fg/DeltaComposeMap.spv",
    "third_party/delta_fg/DeltaComposeQuads.spv",
    "third_party/delta_fg/DeltaComposeMapRounded.spv",
):
    assert (root / rel).is_file(), f"missing W1c file: {rel}"

# Helper to extract function bodies by matching balanced braces
def extract_func_body(text: str, sig_substr: str) -> str:
    idx = text.find(sig_substr)
    assert idx != -1, f"function signature not found: {sig_substr}"
    brace = text.find("{", idx)
    assert brace != -1, f"opening brace not found for: {sig_substr}"
    depth = 0
    for i in range(brace, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[brace:i + 1]
    raise AssertionError(f"unbalanced braces for: {sig_substr}")

cl_txt = (root / "src/vulkan/xvk_commandlist.cpp").read_text(encoding="utf-8")
emit_dispatch_body = extract_func_body(cl_txt, "void CommandList::EmitDispatch(")
emit_barrier_body = extract_func_body(cl_txt, "void CommandList::EmitBarrier(")
begin_body = extract_func_body(cl_txt, "HRESULT CommandList::Begin(")
close_body = extract_func_body(cl_txt, "HRESULT STDMETHODCALLTYPE CommandList::Close(")
fail_body = extract_func_body(cl_txt, "void CommandList::Fail(")
dev_init_body = extract_func_body(xvk_dev, "void Device::InitializeResource(")

# 1. vkCmdDispatch and vkCmdBindPipeline appear ONLY inside EmitDispatch
assert cl_txt.count("vkCmdDispatch(") == emit_dispatch_body.count("vkCmdDispatch(") and cl_txt.count("vkCmdDispatch(") >= 1, \
    "vkCmdDispatch must appear only in CommandList::EmitDispatch"
assert cl_txt.count("vkCmdBindPipeline(") == emit_dispatch_body.count("vkCmdBindPipeline(") and cl_txt.count("vkCmdBindPipeline(") >= 1, \
    "vkCmdBindPipeline must appear only in CommandList::EmitDispatch"

# 2. vkCmdPipelineBarrier2 appears ONLY inside EmitBarrier and Begin
total_bar = cl_txt.count("vkCmdPipelineBarrier2(")
allowed_bar = emit_barrier_body.count("vkCmdPipelineBarrier2(") + begin_body.count("vkCmdPipelineBarrier2(")
assert total_bar == allowed_bar and total_bar >= 2, \
    f"vkCmdPipelineBarrier2 must appear only in EmitBarrier and Begin (total={total_bar}, allowed={allowed_bar})"

# 3. Every function containing vkCmdCopy*, vkCmdFill*, vkCmdClear*, vkCmdWriteTimestamp2 or vkCmdResetQueryPool
#    must have FlushWindow( before it (sole exception: PassStampScope). TryLaunch is in Launch alone, which goes with
#    the window like any other dispatch (see 8).
cmd_funcs = [
    ("CommandList::CopyBufferRegion", "void STDMETHODCALLTYPE CommandList::CopyBufferRegion(", ["vkCmdCopyBuffer("]),
    ("CommandList::CopyResource", "void STDMETHODCALLTYPE CommandList::CopyResource(", ["vkCmdCopyBuffer(", "vkCmdCopyImage("]),
    ("CommandList::CopyTextureRegion", "void STDMETHODCALLTYPE CommandList::CopyTextureRegion(", ["vkCmdCopyBufferToImage(", "vkCmdCopyImageToBuffer(", "vkCmdCopyImage("]),
    ("CommandList::ClearUav", "void CommandList::ClearUav(", ["vkCmdFillBuffer(", "vkCmdClearColorImage("]),
    ("CommandList::EndQuery", "void STDMETHODCALLTYPE CommandList::EndQuery(", ["vkCmdResetQueryPool(", "vkCmdWriteTimestamp2("]),
    ("CommandList::ResolveQueryData", "void STDMETHODCALLTYPE CommandList::ResolveQueryData(", ["vkCmdCopyQueryPoolResults("]),
]
for fname, sig, tokens in cmd_funcs:
    body = extract_func_body(cl_txt, sig)
    fw_pos = body.find("FlushWindow(")
    assert fw_pos != -1, f"{fname} must call FlushWindow("
    for tok in tokens:
        t_pos = body.find(tok)
        assert t_pos != -1, f"{fname} expected token {tok}"
        assert fw_pos < t_pos, f"{fname} must call FlushWindow( before {tok}"

# Verify no unexpected vkCmdCopy/Fill/Clear/ResetQueryPool/WriteTimestamp2/TryLaunch outside checked functions + PassStampScope
pass_stamp_body = extract_func_body(cl_txt, "class PassStampScope")
undo_col_body = extract_func_body(cl_txt, "void CommandList::UndoColumns(")
launch_body = extract_func_body(cl_txt, "bool CommandList::Launch(")
# Cleaner UI's counts are copied by the window's own commit, which has closed it before anything goes out
hud_counts_body = extract_func_body(cl_txt, "void CommandList::CopyHudCounts(")
assert cl_txt.count("CopyHudCounts(") == 2 and "void EmitHudCounts() { self->CopyHudCounts(); }" in cl_txt, \
    "CopyHudCounts must only be called by the commit of the window"
checked_bodies = [pass_stamp_body, undo_col_body, launch_body, hud_counts_body] + [extract_func_body(cl_txt, sig) for _, sig, _ in cmd_funcs]
for tok in ("vkCmdCopy", "vkCmdFill", "vkCmdClear", "vkCmdWriteTimestamp2", "vkCmdResetQueryPool", "TryLaunch("):
    total_tok = cl_txt.count(tok)
    covered_tok = sum(b.count(tok) for b in checked_bodies)
    assert total_tok == covered_tok, f"Uncovered {tok} in xvk_commandlist.cpp (total={total_tok}, covered={covered_tok})"

# 4. FlushWindow( present in Close, Fail, and Device::InitializeResource
assert "FlushWindow(" in close_body, "CommandList::Close must call FlushWindow("
assert "FlushWindow(" in fail_body, "CommandList::Fail must call FlushWindow("
assert "FlushWindow(" in dev_init_body, "Device::InitializeResource must call FlushWindow("

# 4b. The Linux syntax check does not cover xvk_*.cpp: a JSON log line with bare quotes would only fail on Windows
import re as _re
for xvk_file in sorted((root / "src/vulkan").glob("xvk_*.cpp")):
    for num, line in enumerate(xvk_file.read_text(encoding="utf-8").splitlines(), 1):
        assert not _re.search(r'Log\("[^"\\]*\{"[A-Za-z]', line), f"{xvk_file.name}:{num}: unescaped quotes in a log line"
# A Resource holds a reference to its Device: a Device that owns the map images would never be destroyed
assert "Device::EnsureOpticalMapImages" not in xvk_dev and "CommandList::EnsureOpticalMapImages" in cl_txt

# 5. Other xvk routes (D3D12VulkanWmma, Vkd3dInterop) do not enable W1 (7423) or W1c;
# W16 (rewrittenWarpAllEnabled) is wired into the WMMA bridge (model 16) but not Vkd3dInterop.
for route_rel in ("src/vulkan/D3D12VulkanWmma.cpp", "src/vulkan/Vkd3dInterop.cpp"):
    rt_txt = (root / route_rel).read_text(encoding="utf-8")
    assert "rewrittenWarpEnabled" not in rt_txt.replace("rewrittenWarpEnabled = false;", ""), f"{route_rel} must not enable W1"
    assert "opticalComposeEnabled" not in rt_txt, f"{route_rel} must not enable W1c"
assert "rewrittenWarpAllEnabled" in (root / "src/vulkan/D3D12VulkanWmma.cpp").read_text(encoding="utf-8"), \
    "D3D12VulkanWmma.cpp must wire W16 rewrittenWarpAllEnabled"
wmma_txt = (root / "src/vulkan/D3D12VulkanWmma.cpp").read_text(encoding="utf-8")
assert wmma_txt.index("if (xefg_cuda::DeltaWarpAllRequested())") < wmma_txt.index("xvkDesc.subgroupSizeControlEnabled"), \
    "without W16 the WMMA bridge's device must be described as before"
# W16 latch: gone between building a pipeline and the first evaluation, and after a clean exit
cuda_txt = (root / "src/MfgPort/Cuda/cuda_route.cpp").read_text(encoding="utf-8")
assert "EndDeltaWarpAllLatchBuild(latchArmedHere, SUCCEEDED(hr));" in cuda_txt
# A latch whose key lacks the build isn't valid and never arms
assert "key.build = " in cuda_txt[cuda_txt.index("bool BeginDeltaWarpAllLatch("):cuda_txt.index("bool ArmDeltaWarpAllLatch()")]
for clean_rel in ("src/FrameGenerator.cpp", "src/host/XeFgHost.cpp"):
    assert "NoteDeltaWarpAllCleanShutdown(" in (root / clean_rel).read_text(encoding="utf-8"), clean_rel
# An index that depends on the pixel puts the flow window in memory
for warp_src in ("DeltaWarp.comp", "DeltaWarp.hlsl"):
    assert "oy * 3 + ox" not in (root / "third_party/delta_fg" / warp_src).read_text(encoding="utf-8"), warp_src
assert "rewrittenWarpAllEnabled" not in (root / "src/vulkan/Vkd3dInterop.cpp").read_text(encoding="utf-8"), \
    "Vkd3dInterop.cpp must not enable W16"

# 6. Crash latch, UI tooltip, and NOTICE accuracy wording (never "max 1/1023")
vk_rt = (root / "src/vulkan/VulkanRuntime.cpp").read_text(encoding="utf-8")
assert "optical_compose_crash_latch.txt" in vk_rt
assert "XEFG_OPTICAL_COMPOSE_FORCE" in vk_rt
assert "OpticalComposeCommitCount(" in vk_rt
assert "OpticalComposeUiLabel(" in plugin
assert "OpticalCompose" in plugin
assert "4/1023" in plugin
assert "max 1/1023" not in plugin.lower()
notice_txt = (root / "NOTICE.md").read_text(encoding="utf-8")
assert "4/1023" in notice_txt
assert "max 1/1023" not in notice_txt.lower()

# 7. M1 per-feature measurement checks
fm_cpp = (root / "src/Timing/FeatureMeasure.cpp").read_text(encoding="utf-8")
suspend_true_hits = []
for src_file in sorted((root / "src").rglob("*")):
    if src_file.is_file() and src_file.suffix in (".h", ".hpp", ".cpp", ".inl"):
        txt = src_file.read_text(encoding="utf-8", errors="ignore")
        for num, line in enumerate(txt.splitlines(), 1):
            if "suspend(true)" in line and not line.lstrip().startswith("//"):
                suspend_true_hits.append(f"{src_file.relative_to(root)}:{num}")
assert len(suspend_true_hits) == 1 and suspend_true_hits[0].startswith("src/Timing/FeatureMeasure.cpp:"), (
    f"M1: suspend(true) must exist in exactly one place in FeatureMeasure.cpp, found: {suspend_true_hits}"
)

assert "st.pendingFromMenu ? std::vector<std::string>(known.begin(), known.end())" in fm_cpp, "M1: the menu has to measure every known feature, not a list of its own"

bat_bytes = (root / "tools/xefg_measure_test.bat").read_bytes()
assert b"\r\n" in bat_bytes and b"\n" not in bat_bytes.replace(b"\r\n", b""), (
    "M1: tools/xefg_measure_test.bat must use CRLF line endings"
)
fg_txt = (root / "src/FrameGenerator.cpp").read_text(encoding="utf-8")
assert "dlssg_to_xefg_ab.txt" in fg_txt and "FormatAbSummaryCsv" in fg_txt, "M1 must preserve route A/B"
assert "M1 In-Game Feature Measurement" in notice_txt, "M1 Delta-FG credit missing in NOTICE.md"

# 8. P1-B (W3) BarrierSkipper checks
assert "SettleSkipper(" in close_body, "CommandList::Close must call SettleSkipper("
assert "SettleSkipper(" in fail_body, "CommandList::Fail must call SettleSkipper("
assert "SettleSkipper(" in dev_init_body, "Device::InitializeResource must call SettleSkipper("
for tag in ('FlushWindow("copy");', 'FlushWindow("clear");', 'FlushWindow("query");'):
    pos = cl_txt.find(tag)
    assert pos >= 0, f"missing {tag} in xvk_commandlist.cpp"
    assert "SettleSkipper(" in cl_txt[pos:pos + 160], f"missing SettleSkipper( after {tag}"
# The network's layers on CUDA and as cooperative matrices: put off with the window, and launched behind what is waited for
assert 0 <= launch_body.find("SettleSkipper(") < launch_body.find("MarkSkipperUnknown(") < launch_body.find("TryLaunch("), "Launch must settle the skipper first"
raw_body = extract_func_body(cl_txt, "void CommandList::DispatchRaw(")
assert "TryLaunch(" not in raw_body and "if (launches && !window_.IsOpen())" in raw_body, "DispatchRaw must not launch a layer ahead of an open window"

assert "ClearRecordingList(this)" in close_body, "Close must clear only its own recording list"
assert "xvk_waits::kWidenAccessShaderStorageWrite == VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT" in cl_txt, "the widened mask bits must be checked against the Vulkan headers"
assert "overlapModeInUse" in (root / "src/QueueHooks.cpp").read_text(encoding="utf-8"), "a menu click must not change overlap mid-game"

# 9. W1d (OpticalCompose D3D12) regression checks (Spec §7.5)
od_cpp = (root / "src/MfgPort/OpticalD3d12.cpp").read_text(encoding="utf-8")
od_pol = (root / "src/MfgPort/OpticalD3d12Policy.h").read_text(encoding="utf-8")
wm_cpp = (root / "src/MfgPort/Wmma/wmma_route.cpp").read_text(encoding="utf-8")
cu_cpp = (root / "src/MfgPort/Cuda/cuda_route.cpp").read_text(encoding="utf-8")
po_h = (root / "src/PerfOptions.h").read_text(encoding="utf-8")
pl_cpp = (root / "src/Plugin.cpp").read_text(encoding="utf-8")

# Descriptor hooks only enabled when W1d enabled or probe is active
assert "ApplyDeviceExtraSlots" in cu_cpp and "InstallProviderDescriptorHooks" in cu_cpp, "W1d: conditional descriptor hook missing in cuda_route.cpp"
pd_cpp = (root / "src/MfgPort/ProviderDescriptors.cpp").read_text(encoding="utf-8")
assert "xefg_provider_desc::InstallDeviceHooks(" in od_cpp and "InstallProviderDescriptorHooks(" in pd_cpp, "W1d: descriptor hooks must be installed conditionally via ProviderDescriptors"

# warpOld = 0 (CommitAfterNewComposeDispatch) only AFTER new composition dispatch
pos_comp_disp = od_cpp.find("cb.dispatch(list, act.composeArgs.x, act.composeArgs.y, act.composeArgs.z);")
pos_commit = od_cpp.find("gRt.sm.CommitAfterNewComposeDispatch(act.useQuads);")
assert pos_comp_disp > 0 and pos_commit > pos_comp_disp, "W1d: CommitAfterNewComposeDispatch (warpOld=0) must run strictly AFTER new composition dispatch"

# W1d OnDispatch runs BEFORE xefg_dp4a_port::OnDispatch
pos_w1d_disp = wm_cpp.find("xefg_optical_d3d12::OnDispatch(")
pos_dp4a_disp = wm_cpp.find("xefg_dp4a_port::OnDispatch(")
assert pos_w1d_disp > 0 and pos_dp4a_disp > pos_w1d_disp, "W1d: xefg_optical_d3d12::OnDispatch must run before xefg_dp4a_port::OnDispatch"

# Default OFF, and Default Settings leaves it off
assert "opticalComposeD3d12 = false" in po_h or "opticalComposeD3d12{ false }" in po_h, "W1d: opticalComposeD3d12 must default to false"
assert '{ "OpticalComposeD3D12", "XEFG_OPTICAL_COMPOSE_D3D12", 0, 0, ' in po_h, "W1d: OpticalComposeD3D12 must be off in Default Settings"
assert "OpticalComposeD3D12" in pl_cpp, "W1d: OpticalComposeD3D12 ini key missing in Plugin.cpp"
assert "kMaxConstWords = 64u" in (root / "src/MfgPort/Wmma/MfgUNetChainRuntime.h").read_text(encoding="utf-8"), "W1d: ComputeRootState must hold 64 words for 51-word warp"

# In a cbuffer each element of a scalar array takes 16 bytes: padding made of one moves every field after it.
import re
for name in ("DeltaMotionMap", "DeltaWarpMap", "DeltaCompose", "DeltaCompositionQuads"):
    src = (root / f"third_party/delta_fg/{name}.hlsl").read_text(encoding="utf-8")
    for block in re.findall(r"cbuffer[^{]*\{([^}]*)\}", src):
        assert not re.search(r"\b(?:uint|int|float|half|bool)[23]?\s+\w+\s*\[", block), f"W1d: {name}.hlsl has a cbuffer array that is not made of 16-byte elements"
# The motion map: every thread of a group reaches the barrier, and the window isn't read where the splat is smaller than the vectors
map_main = (root / "third_party/delta_fg/DeltaMotionMap.hlsl").read_text(encoding="utf-8").split("void main(")[1]
assert map_main.index("fillWindow(") < map_main.index("GroupMemoryBarrierWithGroupSync()") < map_main.index("return;"), "W1d: DeltaMotionMap.hlsl returns before its barrier"
assert re.search(r"if \(any\(ssz < msz\)\)\s+wx\[i\] = load1\(ni\);\s+else\s+wx\[i\] = WINDOW_AT\(", map_main), "W1d: DeltaMotionMap.hlsl reads its window for a cell past the splat"
for name in ("DeltaCompose", "DeltaCompositionQuads"):
    src = (root / f"third_party/delta_fg/{name}.hlsl").read_text(encoding="utf-8")
    for buf in ("d18", "d19", "d20"):
        assert re.search(rf"StructuredBuffer<(?:uint4|float4)> {buf}\b", src), f"W1d: {name}.hlsl must read {buf} through XeFG's structured view"
assert "device_changed" in od_cpp and "BeginProviderInit" in (root / "src/MfgPort/Cuda/cuda_route.h").read_text(encoding="utf-8"), "W1d: device change and provider generations must be handled"
assert "frameIndex <= 1u" in od_cpp, "W1d: the DLSS-G route counts generated frames from 1"

# 10. ColumnSplat regression checks (Spec §6)
vp_h = (root / "src/vulkan/VulkanPolicy.h").read_text(encoding="utf-8")
prog_cpp = (root / "src/vulkan/xvk_programs.cpp").read_text(encoding="utf-8")
dev_cpp = (root / "src/vulkan/xvk_device.cpp").read_text(encoding="utf-8")
tsv_txt = (root / "third_party/xefg_mfg_programs/vulkan/programs.tsv").read_text(encoding="utf-8")

# 10.1 UndoColumns sets Idle (BeginUndo) strictly BEFORE EmitDispatch
undo_pos = cl_txt.find("void CommandList::UndoColumns(")
assert undo_pos >= 0, "ColumnSplat: UndoColumns missing in xvk_commandlist.cpp"
undo_end = cl_txt.find("void CommandList::CheckColumnSplatConflictOnDispatch(", undo_pos)
undo_body = cl_txt[undo_pos:undo_end]
pos_idle = undo_body.find("colTracker_.BeginUndo();")
pos_emit = undo_body.find("EmitDispatch(origRd")
assert pos_idle >= 0 and pos_emit > pos_idle, "ColumnSplat: UndoColumns must set Idle (BeginUndo) before EmitDispatch"

# 10.2 Reader/writer check runs BEFORE skipper_.Needed in EmitDispatch
ed_pos = cl_txt.find("void CommandList::EmitDispatch(")
ed_end = cl_txt.find("static_assert(xvk_waits::kWidenStageCompute", ed_pos)
ed_body = cl_txt[ed_pos:ed_end]
pos_chk = ed_body.find("CheckColumnSplatConflictOnDispatch(rd);")
pos_skip = ed_body.find("skipper_.Needed(")
assert pos_chk >= 0 and pos_skip > pos_chk, "ColumnSplat: CheckColumnSplatConflictOnDispatch must run before skipper_.Needed in EmitDispatch"

# 10.3 All 3 copy functions, tensor/coopmat branches, aliasing barrier, and Close call conflict checks
for fn_sig in (
    "void STDMETHODCALLTYPE CommandList::CopyBufferRegion(",
    "void STDMETHODCALLTYPE CommandList::CopyResource(",
    "void STDMETHODCALLTYPE CommandList::CopyTextureRegion(",
):
    fp = cl_txt.find(fn_sig)
    assert fp >= 0, f"ColumnSplat: missing {fn_sig}"
    assert "CheckColumnSplatConflictOnResource(" in cl_txt[fp:fp + 700], f"ColumnSplat: {fn_sig} missing conflict check"
dr_pos = cl_txt.find("void CommandList::DispatchRaw(")
dr_body = cl_txt[dr_pos:dr_pos + 1600]
assert 0 <= dr_body.find("CheckColumnSplatConflictOnPsoTables(") < dr_body.find("if (Launch("), "ColumnSplat: a layer that is launched at once must call CheckColumnSplatConflictOnPsoTables first"
assert 0 <= emit_dispatch_body.find("CheckColumnSplatConflictOnDispatch(") < emit_dispatch_body.find("Launch("), "ColumnSplat: and one out of a window CheckColumnSplatConflictOnDispatch"
rb_pos = cl_txt.find("if (hasAliasing)")
assert rb_pos >= 0 and "UndoColumns(\"aliasing\")" in cl_txt[rb_pos:rb_pos + 250], "ColumnSplat: aliasing barrier must undo before barrier"
assert "colTracker_.OnClose(" in close_body and "UndoColumns(\"close\")" in close_body, "ColumnSplat: Close must check colTracker_.OnClose and UndoColumns"

assert "DropConsumedColumns()" in cl_txt[rb_pos:rb_pos + 250], "ColumnSplat: memory handed over after the map read it must not be written again"
assert 'CheckColumnSplatConflictOnResource(resource, "clear")' in cl_txt, "ColumnSplat: a clear of a resource in the splat's memory must be seen before it"
clear_body = extract_func_body(cl_txt, "void CommandList::ClearUav(")
assert 0 <= clear_body.find("ClearDeviceColumnarBuffer(") < clear_body.find("CheckColumnSplatConflictOnResource("), "ColumnSplat: XeFG's own clear of a splat buffer isn't a read of its old columns, which would turn the feature off"
fm_cs = (root / "src/Timing/FeatureMeasure.cpp").read_text(encoding="utf-8")
assert "if (st.usable)" in fm_cs[fm_cs.find("bool ColumnSplatAvailable("):][:700], "ColumnSplat: M1's own suspension must not end its measurement"

note_undone = dev_cpp[dev_cpp.find("void Device::NoteColumnSplatUndone("):][:700]
assert "columnSplatMapped_.store(false" in note_undone, "ColumnSplat: an undo must wait for a pair that goes by the motion map"
assert re.search(r"if \(useMap\) \{\s*device_->NoteColumnSplatMapped\(\);", cl_txt), "ColumnSplat: only a commit with the motion map ends that wait"

# 10.4 Default Settings leaves columnSplat off
assert "columnSplat = false" in po_h, "ColumnSplat: columnSplat must default to false"
assert '{ "ColumnSplat", "XEFG_COLUMN_SPLAT", 0, 0, ' in po_h, "ColumnSplat: ColumnSplat must be off in Default Settings"

# 10.5 Both SHA-256 hashes match programs.tsv rows 7456 and 7463
m4004 = re.search(r'kColumnSplat4004DxilSha256\s*=\s*"([0-9a-f]{64})"', vp_h)
m4000 = re.search(r'kColumnSplat4000DxilSha256\s*=\s*"([0-9a-f]{64})"', vp_h)
assert m4004 and m4000, "ColumnSplat: SHA-256 constants missing in VulkanPolicy.h"
tsv_by_id = {}
for line in tsv_txt.splitlines():
    parts = line.split("\t")
    if len(parts) >= 7 and parts[0].isdigit():
        tsv_by_id[parts[0]] = parts[6].strip()
assert tsv_by_id.get("7456") == m4004.group(1), "ColumnSplat: 4004B SHA-256 mismatch with programs.tsv row 7456"
assert tsv_by_id.get("7463") == m4000.group(1), "ColumnSplat: 4000B SHA-256 mismatch with programs.tsv row 7463"

# 10.6 Missing/failing ColumnSplat shaders do NOT disable W1c
cs_load_pos = prog_cpp.find("if (manifest.hasColumnShaders)")
cs_load_end = prog_cpp.find("loadedSet.loaded = true;", cs_load_pos)
assert cs_load_pos >= 0 and cs_load_end > cs_load_pos, "ColumnSplat: optional loader block missing in xvk_programs.cpp"
assert "return false;" not in prog_cpp[cs_load_pos:cs_load_end], "ColumnSplat: missing/bad ColumnSplat shader must not fail LoadOpticalFromDisk"
cs_dev_pos = dev_cpp.find("else if ((isSplat4004 || isSplat4000)")
cs_dev_end = dev_cpp.find("if (SUCCEEDED(hr) && pso->tensorLayer()", cs_dev_pos)
assert cs_dev_pos >= 0 and cs_dev_end > cs_dev_pos, "ColumnSplat: Splat PSO block missing in xvk_device.cpp"
assert "DisableOpticalCompose" not in dev_cpp[cs_dev_pos:cs_dev_end] and "MarkOpticalMapFailed" not in dev_cpp[cs_dev_pos:cs_dev_end], "ColumnSplat: splat pipeline failure must not disable W1c"

# dxc must keep XeFG's order of a * b * c: at exactly 1.5 times the motion vectors another one picks other vectors
for line in (root / ".github/workflows/build.yml").read_text(encoding="utf-8").splitlines():
    if "cs_6_4" in line and "O3" in line and "delta_fg" in line and "-spirv" not in line:
        assert "aggressive-reassociation" in line, line.strip()
bdw_order = (root / "tools/BuildDeltaWarp.py").read_text(encoding="utf-8")
assert bdw_order.count("*DXC_ORDER") == 2 and bdw_order.count('*spec.get("dxc_flags", DXC_ORDER)') == 1 and bdw_order.count('"dxc_flags": ') == 1, \
    "BuildDeltaWarp.py: only the network kernels, which are sums of integers, go without DXC_ORDER"

# 11. DX-A..DX-D (D3D12 ColumnSplat + SharpMotion) regression checks (Spec §7.4)
wmma_cpp = (root / "src/MfgPort/Wmma/wmma_route.cpp").read_text(encoding="utf-8")
col_pol_h = (root / "src/MfgPort/D3d12ColumnPolicy.h").read_text(encoding="utf-8")

# 11.1 ClearUnorderedAccessViewUint hook (slot 49) gated strictly by NeedsColumnSplat()
assert "kClearUavUintSlot = 49" in wmma_cpp, "DX-C: ClearUnorderedAccessViewUint must hook vtable slot 49"
assert "xefg_optical_d3d12::NeedsColumnSplat()" in wmma_cpp, "DX-C: ClearUavUint hook must gate on NeedsColumnSplat()"

# 11.2 DeltaSharpQuads.hlsl must have no bare flowStep.w / flowStep.xy outside TIME_RATIO/FLOW_SCALE macros
sharp_hlsl = (root / "third_party/delta_fg/DeltaSharpQuads.hlsl").read_text(encoding="utf-8")
sharp_no_macros = "\n".join(
    line for line in sharp_hlsl.splitlines()
    if not line.lstrip().startswith("#define TIME_RATIO") and not line.lstrip().startswith("#define FLOW_SCALE")
)
assert "flowStep.w" not in sharp_no_macros and "flowStep.xy" not in sharp_no_macros, \
    "DX-A: DeltaSharpQuads.hlsl must use TIME_RATIO / FLOW_SCALE instead of bare flowStep.w / flowStep.xy"

# 11.3 No scalar array padding in new HLSL cbuffers (uint pad[N] etc.)
for name in ("DeltaSplatClear", "DeltaSplat", "DeltaSharpQuads"):
    hsrc = (root / f"third_party/delta_fg/{name}.hlsl").read_text(encoding="utf-8")
    for block in re.findall(r"cbuffer[^{]*\{([^}]*)\}", hsrc):
        assert not re.search(r"\b(?:uint|int|float|half|bool)[23]?\s+\w+\s*\[", block), \
            f"DX-A: {name}.hlsl has a cbuffer scalar array that misaligns fields"

# 11.4 W16 crash-latch fix: cleared immediately after PSO creation finishes and re-armed on first commit
assert "ClearCrashLatchLocked(/*markCleared=*/false);" in od_cpp, "DX-C: W1d PSO latch must clear after PSO build"

# 11.5 M1 usable flag independent of suspend toggle (Spec §7.1 & §7.4 #5)
assert "IsUsableForMeasure()" in col_pol_h and "IsUsableForMeasure()" in od_cpp, "DX-D: usable must use IsUsableForMeasure()"
assert "st.columnSplatUsable" in fm_cs and "st.sharpMotionUsable" in fm_cs, "DX-D: FeatureMeasure must check columnSplatUsable/sharpMotionUsable"
assert "SetForceDisableSharpForMeasure(" in fm_cs, "DX-D: FeatureMeasure must force-disable SharpMotion when measuring W1d/warp"

# 11.6 INI keys, kAllKeys, Default Settings, which leaves columnSplatD3d12 off
assert "columnSplatD3d12 = false" in po_h, "DX-D: columnSplatD3d12 must default to false"
assert '{ "ColumnSplatD3D12", "XEFG_COLUMN_SPLAT_D3D12", 0, 0, ' in po_h, "DX-D: ColumnSplatD3D12 must be off in Default Settings"
for key in ("ColumnSplatD3D12", "SharpMotion"):
    assert f'"{key}"' in pl_cpp, f"DX-D: {key} missing from Plugin.cpp"
assert "Plugin::options.columnSplatD3d12 = false;" in pl_cpp and "Plugin::options.sharpMotion = false;" in pl_cpp, \
    "DX-D: Reset Defaults must reset columnSplatD3d12 and sharpMotion"

# 12. DX-E..DX-G (D3D12 Tier 4 Cleaner UI r4) regression checks (Spec §7.4)
hud_pol_h = (root / "src/HudTierPolicy.h").read_text(encoding="utf-8")
od_pol_h = (root / "src/MfgPort/OpticalD3d12Policy.h").read_text(encoding="utf-8")

# 12.1 New HUD HLSL has no bare flowStep.w / flowStep.xy outside TIME_RATIO/FLOW_SCALE macros
for name in ("DeltaHudResetLists", "DeltaHudMask", "DeltaHudGrow", "DeltaHudNear", "DeltaHudLayer", "DeltaHudTiles"):
    hsrc = (root / f"third_party/delta_fg/{name}.hlsl").read_text(encoding="utf-8")
    no_macros = "\n".join(
        line for line in hsrc.splitlines()
        if not line.lstrip().startswith("#define TIME_RATIO") and not line.lstrip().startswith("#define FLOW_SCALE")
    )
    assert "flowStep.w" not in no_macros and "flowStep.xy" not in no_macros, \
        f"DX-F: {name}.hlsl must use TIME_RATIO / FLOW_SCALE instead of bare flowStep.w / flowStep.xy"
    for block in re.findall(r"cbuffer[^{]*\{([^}]*)\}", hsrc):
        assert not re.search(r"\b(?:uint|int|float|half|bool)[23]?\s+\w+\s*\[", block), \
            f"DX-F: {name}.hlsl has a cbuffer scalar array that misaligns fields"

# 12.2 Separate Tier 4 crash latch file, armed before PSO build, cleared after, re-armed on first HUD commit
assert "cleaner_ui_d3d12_crash_latch.txt" in od_cpp, "DX-F: Tier 4 must use a separate crash latch file"
assert "ClearCleanerUiLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);" in od_cpp, \
    "DX-F: Tier 4 PSO latch must clear after PSO build with keepRetry=true"
assert "ArmCleanerUiLatchLocked();" in od_cpp, "DX-F: Tier 4 latch must arm before PSO create and on first HUD commit"

# 12.3 cleanerUiUsable must not depend on M1 suspend flag (Spec §7.1 & §7.4 #5)
assert "st.cleanerUiUsable" in fm_cs, "DX-G: FeatureMeasure must check cleanerUiUsable"
assert "SetForceDisableCleanerUiForMeasure(" in fm_cs, "DX-G: FeatureMeasure must force-disable Cleaner UI when measuring W1d/warp"
assert "EvaluateCleanerUiGate" in od_pol_h and "EvaluateCleanerUiGate" in od_cpp, \
    "DX-F: Cleaner UI gate must use EvaluateCleanerUiGate"

# 12.4 Migration §6.1 & kHudTierModeMax clamping everywhere
assert "kHudTierModeMax" in hud_pol_h and "MigrateHudTierMode" in hud_pol_h, "DX-E: kHudTierModeMax & MigrateHudTierMode required"
assert "kHudTierModeMax" in pl_cpp, "DX-E: Plugin.cpp must clamp hudTierMode with kHudTierModeMax"

# 12.5 INI keys, kAllKeys, Reset Defaults, and menu checkbox for Tier 4
for key in ("HudTier4Auto", "CleanerUiLayer"):
    assert f'"{key}"' in pl_cpp, f"DX-E/G: {key} missing from Plugin.cpp"
assert "Allow Tier 4 in Auto (Experimental)" in pl_cpp, "DX-G: Allow Tier 4 in Auto checkbox missing from Plugin.cpp"

# 12.5b The PSOs of ColumnSplat and Sharper motion are made with the crash latch of W1d armed
colw = od_cpp[od_cpp.index("void BuildColSharpPsosWorker("):]
assert 0 < colw.index("ArmCrashLatchLocked();") < colw.index('createPso("D12SplatClear", gRt.blobs.splatClear'), "DX-C: arm the latch before the PSOs"

# 12.5c The package has the DXIL that the run made of the HLSL, all of it, and the checks in the job beside run on what the same action makes
steps = (root / ".github/workflows/build.yml").read_text(encoding="utf-8").split("\n      - name: ")
# GitHub refuses the whole file, and says nothing of why, when a script with an expression in it is longer than 21000 characters
for step in steps[1:]:
    script = "\n".join(line[10:] for line in step.partition("\n        run: |\n")[2].splitlines()) # without the file's indentation
    assert "${{" not in script or len(script) < 21000, f"{step.splitlines()[0]}: {len(script)} characters with an expression in them, put it into env"
at = lambda name: next(i for i, s in enumerate(steps) if s.startswith(name))
built, packed = (root / ".github/actions/delta-fg-dxil/action.yml").read_text(encoding="utf-8"), steps[at("Vulkan models")]
makes = [i for i, s in enumerate(steps) if "uses: ./.github/actions/delta-fg-dxil" in s]
assert len(makes) == 2 and makes[0] < at("Vulkan models") < at("All of Delta-FG's shaders are in the package") < makes[1] < at("Verify W1b"), \
    "CI: build the DXIL before it's copied, look at all of the package, and make it for the checks"
for what in ("--build-dxil", "--build-warp-variants-dxil", "--build-d3d12-optical", "--build-d3d12-column-sharp", "--build-d3d12-tier4", "--build-d3d12-wave32"):
    assert f'"{what}"' in built, f"CI: {what} is missing"
for what in ("--require-d3d12-optical", "--require-warp-variants-dxil", "--require-d3d12-column-sharp", "--require-d3d12-tier4", "--require-d3d12-wave32"):
    assert what in packed, f"CI: the package has to be checked with {what}"
for name in ("Verify W1b", "Verify W16", "Verify W1d", "Verify DX12 ColumnSplat", "Verify DX12 Tier 4", "Verify DX12 wave32"):
    assert "xefg_mfg_programs\\delta_fg" in steps[at(name)] and "tested here" in steps[at(name)], f"CI: {name} has to compare with the package"

# 12.5d A release is the artifact of a green Build run. It doesn't build a package of its own, which would miss what build.yml adds later
release = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
for word in ("msbuild", "dxc", "actions/checkout", "Copy-Item", "Compress-Archive"):
    assert word not in release, f"release.yml: {word}: it has to publish Build's artifact, not a package of its own"
for word in ("actions/workflows/build.yml/runs", 'branch="$BRANCH"', 'head_sha="$SHA"', '.conclusion == "success"', "sha256sum --check", '--target "$SHA"'):
    assert word in release, f"release.yml: {word} is missing"
staged = steps[at("Stage")]
assert "staging\\custom\\XeMFG XMX\\dlssg" in staged and '"custom/XeMFG XMX/dlssg/xefg_mfg_programs/build_id.txt"' in release, "release.yml looks for the build's stamp where Stage doesn't put it"
assert re.search(r"name: dlssg-to-xefg-\$\{\{ github\.run_number \}\}\n\s+path: staging\n", (root / ".github/workflows/build.yml").read_text(encoding="utf-8")), "build.yml: the package's name changed, the tests and the two editions are made of dlssg-to-xefg-<run number>"
editions = (root / ".github/workflows/build.yml").read_text(encoding="utf-8")
for edition in ("OptiScaler", "Standalone"):
    assert f"name: XeMFG-{edition}-${{{{ github.run_number }}}}\n          path: packages/{edition}\n" in editions, f"build.yml: the {edition} edition isn't there under the name that release.yml asks for"
assert 'name="XeMFG-$edition-$NUMBER"' in release and "for edition in OptiScaler Standalone; do" in release, "release.yml asks for other artifacts than build.yml's two editions"

# 12.5d2 The two editions: what may not be handed on stays out, every file of others has its hash, the guides can be written, and the settings that they name are there
import subprocess, tempfile
pack = root / "tools/package"
others = [line.split() for line in (pack / "others.tsv").read_text(encoding="utf-8").splitlines() if line and line[0] != "#"]
assert len(others) > 10 and all(len(o) == 3 and re.fullmatch("[0-9a-f]{64}", o[0]) and o[2].startswith("https://") for o in others), "others.tsv: SHA-256, name, address"
# The two for Intel's Arc graphics have the names of NVIDIA's, as OptiScaler asks for them, and aren't NVIDIA's. Only these two archives, by their hash
for_arc = {"arc-nvngx.7z": "3a4920ed2704f623719869c131a6eac45a55bc2cbf3a5a3829bfad7f890a1b39", "arc-nvngx_dlssd.7z": "baec14a19ba7ef965691a58b40e33a654aa33c0c4bf5f2e005aa7e6d13bbf14e"}
assert not any(re.search(r"xess_fg|nvngx|streamline|github.*/NVIDIA", o[2], re.I) for o in others if for_arc.get(o[1]) != o[0]), "others.tsv: NVIDIA's dlls and XeFG may not be in a package"
make = (pack / "make_packages.sh").read_text(encoding="utf-8")
assert '-iname "nvngx_*.dll" -o -iname "sl.*.dll" -o -iname "libxess_fg.dll"' in make and 'rr="$opti/$mod/rr"' in make, "make_packages.sh: NVIDIA's and XeFG stay out, and AMD's dlls stay out of the folder in which OptiScaler looks for the mod's"
for folder in re.findall(r'L"fsr4\\\\([a-z0-9-]+)\\\\"', (root / "src/standalone/front/FsrCards.h").read_text(encoding="utf-8")):
    assert folder in re.search(r"for card in ([^;]+); do", make)[1].split(), f"make_packages.sh: FsrCards.h looks for fsr4\\{folder}"
get_files = (pack / "Get-files.bat").read_text(encoding="ascii")
assert get_files.count("#SCRIPT#") == 2 and get_files.index("exit /b") < get_files.rindex("#SCRIPT#") and "$edition = '@EDITION@'" in get_files, "Get-files.bat: the batch part has to end before the script"
# The one for Linux gets the same files, and is in each of the three packages
get_sh = (pack / "Get-files.sh").read_text(encoding="ascii")
assert subprocess.run(["bash", "-n", pack / "Get-files.sh"]).returncode == 0 and "edition='@EDITION@'" in get_sh and "\r" not in get_sh, "Get-files.sh"
hashes = lambda text: {h.lower() for h in re.findall(r"\b[0-9a-fA-F]{64}\b", text)}
assert len(hashes(get_sh)) == 4 and hashes(get_sh) < hashes(get_files) and set(re.findall(r"/(?:DLSS|xess)/([0-9a-f]{40})", get_sh)) < set(re.findall(r"/(?:DLSS|xess)/([0-9a-f]{40})", get_files)), "Get-files.sh gets other files than Get-files.bat"
assert '"$here/Get-files.sh" > "$1/Get-files.sh"' in make and "custom Get-files.sh" in (root / "linux/package/make.sh").read_text(encoding="utf-8"), "Get-files.sh isn't in the packages"
with tempfile.TemporaryDirectory() as there:
    for edition in ("OptiScaler", "Standalone"):
        to = Path(there) / edition
        subprocess.run([sys.executable, str(pack / "make_guides.py"), str(root), edition, str(to)], check=True)
        for text in to.glob("*.txt"):
            assert "**" not in text.read_text(encoding="utf-8-sig") and b"\r\n" in text.read_bytes(), f"{text.name}: not plain text"
    assert "https://github.com/ThirteenAG/Ultimate-ASI-Loader" in (Path(there) / "Standalone/00-START-HERE.txt").read_text(encoding="utf-8-sig"), "the standalone's guide: where the ASI loader is"

# 12.5e DX-W: off by default, never a reason for Sharper motion or Cleaner UI to go off, and M1 gives it back
assert "std::atomic_bool composeWave32 = false;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and '"ComposeWave32", "FastNetworksD3D12", "SharpMotion"' in pl_cpp \
    and "Plugin::options.composeWave32 = false;" in pl_cpp and "composeWave32" not in po_h, "DX-W: off by default, in kAllKeys and Reset Defaults, not recommended"
assert "ComposeWave32Suspend(false);" in fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):][:900], "DX-W: RestoreAllTogglesLocked must give the waves of 32 back"
for name in ("DeltaCompositionQuads.hlsl", "DeltaSharpQuads.hlsl"):
    hlsl = (root / "third_party/delta_fg" / name).read_text(encoding="utf-8")
    assert hlsl.count("#ifdef COMPOSE_WAVE\n[WaveSize(COMPOSE_WAVE)]\n#endif\n[numthreads(8, 8, 1)]\n") == hlsl.count("[numthreads(") == 2, f"DX-W: {name}"
od_w = (root / "src/MfgPort/OpticalD3d12.cpp").read_text(encoding="utf-8")
assert not re.search(r'(?:&&|\|\||=)\s*createPso\("\w+", gRt\.blobs\.\w+W32', od_w), "DX-W: a W32 pipeline that can't be made must not count against the others"

# 12.5f The faster network kernels of DX12: the mod dispatches them the way they are compiled, a failure of theirs never takes a part
# with it, and they are on by default (RDNA 2 only), in every list, and given back by M1
import sys
sys.path.insert(0, str(root / "tools"))
sys.dont_write_bytecode = True
import BuildDeltaWarp as bdw_net
fast_h = (root / "src/MfgPort/Dp4aFastKernels.h").read_text(encoding="utf-8")
specs = {s["name"]: dict(d.split("=") for d in s["defines"]) for s in bdw_net.D3D12_NETWORK_SHADERS}
assert re.findall(r'\{ "(D12Net\w+)", xefg_dp4a_perf::kDotPortPart(\w+), (\d+)u \}', fast_h) == [
    ("D12NetCoarseDown", "Coarse", "0"), ("D12NetRefineDown", "Refine", "0"), ("D12NetRefineConv", "Refine", "0"),
    *(("D12NetUNet" + n, "UNet", n) for n in ("0", "7", "9", "11"))] and len(specs) == 7, "Dp4aFastKernels.h: kItems"
numbers = lambda row: [re.sub(r"^(\d+)u$", r"\1", x.strip()) for x in row.split(",")][2:]  # without the blob and its size
flag = {"0": "false", "1": "true"}
for member, name in (("coarseDown", "D12NetCoarseDown"), ("refineDown", "D12NetRefineDown"), ("refineConv", "D12NetRefineConv")):
    spec = specs[name]  # the table's KSPLIT counts the parts, of the taps and of the input's blocks
    assert numbers(re.search(member + r"\{([^}]*)\};", fast_h).group(1)) == [spec[k] for k in ("OC", "PX", "LANES", "WAVES")] + \
        [str(int(spec["KSPLIT"]) * int(spec["BSPLIT"]))], f"Dp4aFastKernels.h: {member} isn't what {name} is compiled as"
rows = re.findall(r"\{([^{}]*)\}", re.search(r"unet\[kUNetLayers\]\{(.*?)\n\t\};", fast_h, re.S).group(1))
assert len(rows) == 12
for layer, row in enumerate(rows):
    spec = specs.get(f"D12NetUNet{layer}")
    want = [spec[k] for k in ("OC", "PX", "LANES", "WAVES", "OSPLIT", "BSPLIT", "TW")] + [flag[spec["PATCH"]], flag[spec["UP"]]] if spec else []
    assert numbers(row) == want, f"Dp4aFastKernels.h: U-Net layer {layer} isn't what its kernel is compiled as"
# Those with loops run with the numbers of the three above, so nothing but the loops may be different in them
loop_specs = bdw_net.D3D12_LOOP_SHADERS
assert re.findall(r'"(D12NetLoops\w+)"', fast_h) == [s["name"] for s in loop_specs] == ["D12NetLoops" + n for n in ("CoarseDown", "RefineDown", "RefineConv")], "Dp4aFastKernels.h: kLoopItems"
for spec in loop_specs:
    assert dict(d.split("=") for d in spec["defines"]) == specs[spec["name"].replace("Loops", "")] | {"UNROLL": "1", "LOOPS": "1"}, f"{spec['name']}: other than its loops"
np_f = (root / "src/MfgPort/Dp4aNetworkPort.cpp").read_text(encoding="utf-8")
assert "const bool isFastDelta = job.blob.fast || " in np_f and "gFast.failed.store(true" in np_f, "a faster kernel that can't be made must not turn its part off"
for part in ("RecordCoarse", "RecordRefine", "RecordUNet"):
    body = np_f[np_f.index(f"Result {part}(Recording& r)"):]
    body = body[:body.index("\n}\n")]
    assert body.count("FastReady(device.Get(), r, ") == 1 and body.index("readyState == ReadyState::Failed") < body.index("FastReady("), f"{part}: upstream's kernels come first"
assert "std::atomic_bool fastNetworksD3d12 = true;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and "Plugin::options.fastNetworksD3d12 = true;" in pl_cpp \
    and "std::atomic_bool fastNetworks = true;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and "Plugin::options.fastNetworks = true;" in pl_cpp, "the faster networks are on by default, and after Reset Defaults (they only count on RDNA 2)"
assert "FastNetworksD3d12Suspend(false);" in fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):][:900], "RestoreAllTogglesLocked must give the faster networks of DX12 back"
for host in ("src/host/XeFgHost.cpp", "src/FrameGenerator.cpp"):
    assert "xefg_dp4a_port::ConfigureFastNetworks(" in (root / host).read_text(encoding="utf-8"), f"{host}: the faster networks' folder"

# 12.5g The U-Net's chain on the CUDA path: off by default, in every list, given back by M1, and its fatbin has every kernel
cuda_dir = root / "src/MfgPort/Cuda"
assert "std::atomic_bool cudaChain = false;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and "Plugin::options.cudaChain = false;" in pl_cpp \
    and '"ColumnSplat", "CudaChain"\n' in pl_cpp and 'getBoolSetting("CudaChain"' in pl_cpp and "cudaChain" not in po_h, "CudaChain: off by default, in kAllKeys and Reset Defaults, not recommended"
assert "CudaChainSuspend(false);" in fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):][:900], "RestoreAllTogglesLocked must give the CUDA chain back"
chain_plan = (cuda_dir / "CudaChainPlan.h").read_text(encoding="utf-8")
chain_ps1 = (root / "tools/GenerateXeFgCuda.ps1").read_text(encoding="utf-8")
helpers = set(re.findall(r'"(chain_\w+)"', chain_plan))
assert helpers and helpers == set(re.findall(r"'(chain_\w+)'", chain_ps1)) == set(re.findall(r"XEFG_CUDA_KERNEL void (?:__launch_bounds__\([^)]*\) )?(chain_\w+)\(", (cuda_dir / "xefg_cuda_chain.cu").read_text(encoding="utf-8"))), \
    "the chain's kernels: CudaChainPlan.h, xefg_cuda_chain.cu and GenerateXeFgCuda.ps1 have to name the same"
assert "Build-Fatbin 'xefg_cuda_chain'" in chain_ps1, "GenerateXeFgCuda.ps1 has to build the chain's fatbin"

# 12.5h The U-Net on ACO's machine code: off by default, in every list, given back by M1 and by both shutdowns, in the package, and each kernel's file is
# named by the pack's builder in the order that the dll reads it in. aco.yml checks the kernels themselves
aco_h, aco_py = ((root / p).read_text(encoding="utf-8") for p in ("src/MfgPort/Aco/AcoUNetPolicy.h", "tools/aco/BuildAcoUNet.py"))
assert "std::atomic_bool acoUNet = false;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and "Plugin::options.acoUNet = false;" in pl_cpp and '"AcoUNet", ' in pl_cpp \
    and 'f("AcoUNet", o.acoUNet);' in pl_cpp and 'getBoolSetting("AcoUNet"' in pl_cpp and '{ "AcoUNet", "XEFG_ACO_UNET", 0, 0, 0, 0, ' in po_h, "AcoUNet: off by default, by every button, and in every list"
assert '"aco_unet",' in (root / "src/Timing/AbPolicy.h").read_text(encoding="utf-8") and 'if (name == "aco_unet")' in fm_cs and "AcoUNetSuspend(false);" in fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):][:1000], "M1: aco_unet"
for f in ("src/FrameGenerator.cpp", "src/host/XeFgHost.cpp"):
    assert "xefg_wmma::NoteAcoUNetCleanShutdown(" in (root / f).read_text(encoding="utf-8"), f"{f}: a game that ends as it should is taken for one that crashed on ACO's kernels"
assert r'Copy-Item "src\MfgPort\Aco\aco_unet.bin" $aco' in (root / ".github/workflows/build.yml").read_text(encoding="utf-8"), "aco_unet.bin isn't in the package"
names = re.findall(r"\b[A-Z]\w+", re.sub(r"//[^\n]*", "", re.search(r"enum class Kernel : uint8_t\s*\{(.*?)\};", aco_h, re.S).group(1)))[:-1]
import hashlib
import struct
aco_bin = (root / "src/MfgPort/Aco/aco_unet.bin").read_bytes()
aco_rows = [r.split("\t") for r in (root / "src/MfgPort/Aco/aco_unet.tsv").read_text(encoding="utf-8").splitlines()[1:]]
assert len(names) == 20 and [n for i, n in enumerate(r[0] for r in aco_rows[:-1]) if i == 0 or aco_rows[i - 1][0] != n] == names, "AcoUNetPolicy.h and BuildAcoUNet.py have the kernels in another order"
assert aco_bin[:8] == b"XEMFGACO" and hashlib.sha256(aco_bin[48:]).digest() == aco_bin[16:48] and hashlib.sha256(aco_bin).hexdigest() == aco_rows[-1][-1], "aco_unet.bin isn't the one that aco_unet.tsv lists"
machines = {"gfx1100": 65, "gfx1101": 70, "gfx1102": 71, "gfx1103": 68, "gfx1150": 67, "gfx1151": 74, "gfx1152": 85, "gfx1153": 88, "gfx1200": 72, "gfx1201": 78}
entries = [struct.unpack_from("<BBHII", aco_bin, 48 + 12 * i) for i in range(struct.unpack_from("<I", aco_bin, 12)[0])]
listed = {(names.index(r[0]), machines[c]): r[-1] for r in aco_rows[:-1] for c in r[1].split(",")}
assert {(e[0], e[1]) for e in entries} == set(listed) and all(hashlib.sha256(aco_bin[e[3]:e[3] + e[4]]).hexdigest() == listed[e[0], e[1]] for e in entries), "a kernel in aco_unet.bin has another sum than aco_unet.tsv says"

# The same option in a Vulkan game: with it off the driver is asked nothing new and no dispatch is looked at, and a device that the driver refuses loses this first
vh_cs, ac_vk = ((root / p).read_text(encoding="utf-8") for p in ("src/vulkan/VulkanHost.cpp", "src/vulkan/AcoVulkan.h"))
assert "const bool acoWanted = acoAllowed && xefg_wmma::AcoVulkanWanted();" in vh_cs and "acoWanted ? static_cast<void*>(&binariesSupported) : &coopSupported" in vh_cs, "ACO on Vulkan: off, the driver is asked nothing new"
assert 0 < vh_cs.index("if (result != VK_SUCCESS && edit && edit->record.aco)") < vh_cs.index("if (result != VK_SUCCESS && edit && edit->tensorAdded)"), "ACO on Vulkan: a refused device loses this first"
assert "wanted.load(std::memory_order_acquire) != xefg_aco::Mode::Off" in ac_vk, "ACO on Vulkan: off, no dispatch is looked at"
assert r"src\vulkan\AcoVulkan.cpp" in (root / "dlssg-to-xefg.vcxproj").read_text(encoding="utf-8"), "AcoVulkan.cpp isn't built"

# RX 6000 has machine code for all three networks, as one more set of the DP4A port's faster kernels: the same option, one file in the package, a byte of it that is another one and
# none is used, and nothing of it is handed to AMD's driver unless the option is on
r2_bin, r2_h, dp_cs = (root / "src/MfgPort/Aco/aco_rdna2.bin").read_bytes(), *((root / p).read_text(encoding="utf-8") for p in ("src/MfgPort/Aco/AcoRdna2Kernels.h", "src/MfgPort/Dp4aNetworkPort.cpp"))
r2_rows = [r.split("\t") for r in (root / "src/MfgPort/Aco/aco_rdna2.tsv").read_text(encoding="utf-8").splitlines()[1:]]
r2_names = re.findall(r'^\t\{ "(\w+)", AcoRdna2Kernel::', r2_h, re.M)
assert len(r2_names) == 29 and r2_names == [r[0] for r in r2_rows[:-1]], "AcoRdna2Kernels.h and aco_rdna2.tsv have the kernels in another order"
assert r2_bin[:8] == b"XEMFGACO" and hashlib.sha256(r2_bin[48:]).digest() == r2_bin[16:48] and hashlib.sha256(r2_bin).hexdigest() == r2_rows[-1][-1], "aco_rdna2.bin isn't the one that aco_rdna2.tsv lists"
assert r'Copy-Item "src\MfgPort\Aco\aco_rdna2.bin"' in (root / ".github/workflows/build.yml").read_text(encoding="utf-8"), "aco_rdna2.bin isn't in the package"
assert "(test == 9u || (test == 0u && AcoWanted())) ? ReadAcoKernels(" in dp_cs and "std::memcmp(sum.data(), head.sha256, sum.size()) == 0)" in dp_cs, "RX 6000's ACO kernels: only with the option, and only the file of this build"
assert pl_cpp.count("xefg_dp4a_port::SetAcoKernels(") == 4 and "xefg_dp4a_port::SetAcoKernels(" in (root / "src/host/XeFgHost.cpp").read_text(encoding="utf-8"), "RX 6000's ACO kernels: the option doesn't get there from everywhere"

# 12.5i The U-Net's last step with the composition: off by default, in every list, given back by M1 and by both shutdowns. A step that was left out is recorded before
# any other pass, before barriers that give its textures' memory away, before another heap and at the end of the list. The interface shown and Cleaner UI keep theirs
ac_h, wr_cs = ((root / p).read_text(encoding="utf-8") for p in ("src/MfgPort/Aco/AcoCompose.h", "src/MfgPort/Wmma/wmma_route.cpp"))
assert "std::atomic_bool acoCompose = false;" in (root / "src/Plugin.h").read_text(encoding="utf-8") and "Plugin::options.acoCompose = false;" in pl_cpp and '"AcoCompose", ' in pl_cpp \
    and 'f("AcoCompose", o.acoCompose);' in pl_cpp and 'getBoolSetting("AcoCompose"' in pl_cpp and '{ "AcoCompose", "XEFG_ACO_COMPOSE", 0, 0, 0, 0, ' in po_h, "AcoCompose: off by default, by every button, and in every list"
assert '"aco_compose",' in (root / "src/Timing/AbPolicy.h").read_text(encoding="utf-8") and 'if (name == "aco_compose")' in fm_cs and "AcoComposeSuspend(false);" in fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):][:1000], "M1: aco_compose"
assert "gAcoComposeLatch.End();" in wr_cs[wr_cs.index("void NoteAcoUNetCleanShutdown("):][:300], "a game that ends as it should is taken for one that crashed on the kernel with the composition"
hook = {n: wr_cs[wr_cs.index(f"void STDMETHODCALLTYPE {n}("):][:1800] for n in ("HookDispatch", "HookResourceBarrier", "HookSetDescriptorHeaps")}
assert hook["HookDispatch"].index("RecordLastStepLate(") < hook["HookDispatch"].index("ScopedAbPass") and "TheCompose().OnBarriers(" in hook["HookResourceBarrier"].split("original.resourceBarrier(")[0] \
    and "TheCompose().End(" in hook["HookSetDescriptorHeaps"].split("original.setDescriptorHeaps(")[0] and "TheCompose().End(" in wr_cs[wr_cs.index("void EndDot4("):][:500], "a last step of the U-Net that was left out isn't recorded in time"
plain = od_cpp[od_cpp.index("const bool plain = "):][:300]
assert all(w in plain for w in ("act.useQuads", "!useHudCompose", "!useSharpQuads", "!useSharpHudless", "!gRt.armedFed", "!showsInterface", "model16")), "AcoCompose: only instead of the composition by quads alone"
assert "Mode::Off || tail.list == nullptr" in ac_h, "AcoCompose.h: off, no step is left out"

# 12.6 windows.h defines near and far away: no member or variable of the code can have those names
for f in (*(root / "src/MfgPort").glob("OpticalD3d12*"), *(root / "src/standalone").rglob("*.cpp"), *(root / "src/standalone").rglob("*.h"),
          *(root / "tests/standalone").glob("*.cpp"), root / "tools/D3D12ComposeCompare.cpp"):
    code = re.sub(r"//[^\n]*|\"(?:[^\"\\\n]|\\.)*\"", "", f.read_text(encoding="utf-8"))
    assert not re.search(r"(?:\.|->|\s)(?:near|far)\s*(?:\{|=|;|\)|,)", code), f"{f.name}: near and far are macros of windows.h"

# 12.7 After a measurement Cleaner UI comes back; the marks of the tiles are waited for; the host says when it missed
restore = fm_cs[fm_cs.index("void RestoreAllTogglesLocked("):]
restore = restore[:restore.index("\n}")]
assert "CleanerUiSuspend(false);" in restore and "SetForceDisableCleanerUiForMeasure(false);" in restore, "DX-G: RestoreAllTogglesLocked must give Cleaner UI back"
assert "EmitSingleUavBarrier(list, cb, gRt.hudTileStamps.Get());" in od_cpp, "DX-F: barrier on the tiles' stamps after the mask"
assert "NotifyCleanerUiCommit(" in (root / "src/host/XeFgHost.cpp").read_text(encoding="utf-8"), "DX-F: the host route must count missed frames"
assert 'SetInt(self, "HudTierModeVersion"' in pl_cpp[pl_cpp.index("kAllKeys[]"):pl_cpp.index("kAllKeys[]") + 3000], \
    "DX-E: Reset Defaults must write HudTierModeVersion again"

print("W1 + W1b + W1c + M1 + W3 + W1d + ColumnSplat + DX-A..DX-G regression checks passed")
PY
