#!/usr/bin/env bash
# Linux regression tests, not a Windows or GPU validation.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
printf '#include "Windows.h"\n' > "$build/windows.h"
common=(-std=c++20 -g -fsanitize=address,undefined -fno-sanitize-recover=all
    -I "$root/src" -I "$here/stubs")
g++ "${common[@]}" "$here/feature_chain_test.cpp" -o "$build/feature-chain"
"$build/feature-chain"
g++ "${common[@]}" "$here/spirv_dot_fuse_test.cpp" -o "$build/spirv-dot-fuse"
"$build/spirv-dot-fuse" --real "$root/third_party/xefg_mfg_programs/vulkan"
# ASan retains unused global provider tables and their Windows dependencies.
# The copy harness uses UBSan; the feature-chain test above uses both sanitizers.
g++ "${common[@]}" -fno-sanitize=address -I "$build" -ffunction-sections -fdata-sections -Wl,--gc-sections \
    '-D__declspec(x)=' -DNOMINMAX -DUNICODE -D_UNICODE -DWIN32_LEAN_AND_MEAN \
    -DVK_USE_PLATFORM_WIN32_KHR -DVK_NO_PROTOTYPES "$here/copy_test.cpp" -o "$build/copy"
"$build/copy"

# Ensure OriginalXeFgExport returns the MinHook trampoline (gEatRealApi.GetVersion), not raw GetProcAddress.
python3 - <<PY
from pathlib import Path
src = Path("$root/src/host/XeFgHost.cpp").read_text()
fn_idx = src.find("FARPROC OriginalXeFgExport(")
assert fn_idx != -1, "OriginalXeFgExport missing"
fn_body = src[fn_idx:fn_idx + 500]
assert "gEatRealApi.GetVersion" in fn_body, "OriginalXeFgExport must return gEatRealApi.GetVersion trampoline"
assert "MH_CreateHook(targetAddr, table[i].handler, &trampoline)" in src, "TryAttachInlineToModule must capture MinHook trampoline"
assert "table[i].assignOriginal(savedApi, trampoline)" in src, "gEatRealApi must store MinHook trampoline"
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
