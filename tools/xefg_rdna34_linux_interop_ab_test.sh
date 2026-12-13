#!/usr/bin/env bash
# XeMFG XMX - RDNA 3 / RDNA 4 on Linux (Proton + RADV): vkd3d-proton interop vs old Vulkan bridge A/B (build 465+)
#
# Put this file next to dlssg_to_xefg_intel_is_better.dll and make it executable (chmod +x).
# Set the game's Steam launch options ONCE to:
#     "/full/path/to/xefg_rdna34_linux_interop_ab_test.sh" %command%
# Then run the script from a terminal (no arguments) for the menu.
# With arguments it is the launch wrapper: it sets the variables of the chosen run and starts the game.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/dlssg_to_xefg_intel_is_better.log"
OUT="$HERE/rdna34_linux_interop_logs"
MODE_FILE="$HERE/.xefg_rdna34_ab_mode"

# ---------------- launch wrapper ----------------
if [ "$#" -gt 0 ]; then
    mode="$(cat "$MODE_FILE" 2>/dev/null)"
    case "$mode" in
        run1_interop)
            export XEFG_GPU_PROFILER=1
            unset XEFG_VKD3D_INTEROP DLSSG_TO_XEFG_VKD3D_INTEROP
            ;;
        run2_old_bridge)
            export XEFG_GPU_PROFILER=1
            export XEFG_VKD3D_INTEROP=0
            ;;
        *)
            # reset / no test: start the game untouched
            ;;
    esac
    exec "$@"
fi

# ---------------- menu ----------------
mkdir -p "$OUT"

count_lines() { grep -cF -- "$1" "$LOG" 2>/dev/null || true; }
has() { grep -qF -- "$1" "$LOG" 2>/dev/null; }

save_run() {
    if [ ! -f "$LOG" ]; then
        echo " No log found at \"$LOG\". Is this script next to the mod DLL?"
        return
    fi
    local run fps result tag n name
    run="$(cat "$MODE_FILE" 2>/dev/null)"; [ -n "$run" ] || run="unnamed"
    read -r -p "FPS you saw (number): " fps
    read -r -p "Image  C = clean  or  G = ghosting/trails ? " result
    case "${result,,}" in c) tag=clean ;; g) tag=ghost ;; *) tag=unknown ;; esac
    n=$(( $(wc -l < "$OUT/results.txt" 2>/dev/null || echo 0) + 1 ))
    name="${n}_${run}_${fps}fps_${tag}"
    cp -f "$LOG" "$OUT/$name.log"

    local build="unknown" gate="none" ready="no" route="other" netpath="other" fellback="no" gput lastgt
    build="$(grep -m1 -o 'Session: build [A-Za-z]* [0-9]* [0-9]* [0-9:]*' "$LOG" | sed 's/Session: build //')"
    [ -n "$build" ] || build="unknown"
    gate="$(grep -m1 -o 'vkd3d_interop "interop":"[a-z_]*"' "$LOG" | sed 's/.*"interop":"\([a-z_]*\)"/\1/')"
    [ -n "$gate" ] || gate="none"
    has 'vkd3d_interop "state":"ready"' && ready="yes"
    has 'WMMA route ready (vkd3d-proton Vulkan interop primary' && route="interop"
    has 'WMMA route ready (Vulkan bridge fallback' && route="old_bridge"
    has 'WMMA route ready (D3D12 native primary' && route="d3d12_native"
    has 'Network path: WMMA, model 16' && netpath="wmma16"
    has 'vkd3d_interop "state":"fell_back"' && fellback="YES"
    has 'vkd3d_interop fallback: legacy D3D12->Vulkan WMMA bridge unavailable' && fellback="XMX_PORT"
    gput="$(count_lines 'GPU time (60-frame avg)')"
    lastgt="$(grep -F 'GPU time (60-frame avg)' "$LOG" | tail -1 | sed 's/.*avg): \([0-9.]*\) ms.*/\1/')"
    [ -n "$lastgt" ] || lastgt="-"

    echo "$name  build=$build gate=$gate ready=$ready route=$route path=$netpath fell_back=$fellback gpu_time_lines=$gput last_gpu_ms=$lastgt" >> "$OUT/results.txt"
    echo
    echo " Saved $name"
    echo "   build          : $build"
    echo "   interop gate   : $gate"
    echo "   interop ready  : $ready"
    echo "   WMMA route     : $route"
    echo "   Network path   : $netpath"
    echo "   fell back      : $fellback"
    echo "   GPU time lines : $gput  (last: $lastgt ms per real frame)"
    [ "$netpath" = "wmma16" ] || echo " WARNING: Network path was not WMMA (model 16). Choose WMMA in the OptiScaler menu, restart the game and redo."
    [ "$gput" = "0" ] && echo " WARNING: no GPU time lines - the launch options are probably not set to this script. Fix them and redo."
    [ "$route" = "d3d12_native" ] && echo " WARNING: this log is from Windows / native D3D12, not Proton. This test is for Linux only."
    if [ "$run" = "run1_interop" ]; then
        [ "$route" = "interop" ] || echo " WARNING: the new interop path was not used (gate: $gate). Send the log anyway."
    fi
    if [ "$run" = "run2_old_bridge" ]; then
        [ "$gate" = "env_disabled" ] || echo " WARNING: XEFG_VKD3D_INTEROP=0 did not reach the game. Check the launch options and redo run 2."
    fi
    [ "$fellback" = "no" ] || echo " WARNING: the WMMA route fell back during the run ($fellback). Send the log."
    echo
    echo " When both runs are saved, press R, then send the \"rdna34_linux_interop_logs\" folder (zip it)."
}

while true; do
    clear
    echo "============================================================"
    echo " XeMFG XMX - RDNA 3 / 4 on Linux: vkd3d interop vs old bridge"
    echo "============================================================"
    echo " Proton + RADV, DX12 game, Network path = WMMA, FG 3x,"
    echo " same spot and settings for every run."
    echo " Steam launch options must be:  \"$HERE/$(basename "$0")\" %command%"
    echo
    echo " Current run: $(cat "$MODE_FILE" 2>/dev/null || echo none)"
    echo
    echo "   1  Run 1: new vkd3d-proton interop (default)"
    echo "   2  Run 2: old Vulkan bridge (XEFG_VKD3D_INTEROP=0)"
    echo
    echo "   S  Save the run you just played"
    echo "   R  Reset (normal play, no test variables)"
    echo "   Q  Quit"
    echo
    echo " Do 1, then 2. Press S after EVERY run."
    echo
    read -r -p "Choose: " choice
    case "${choice,,}" in
        1|2)
            if [ "$choice" = "1" ]; then echo run1_interop > "$MODE_FILE"; else echo run2_old_bridge > "$MODE_FILE"; fi
            echo
            echo " Set. NOW:"
            echo "  1. Start the game from Steam (Network path = WMMA, FG 3x)."
            echo "  2. Go to the test spot and stay there about 60 s (move the camera only a little)."
            echo "     Note the FPS and watch for ghosting / trails."
            echo "  3. Close the game, come back here and press S."
            read -r -p " Press Enter..." _
            ;;
        s) save_run; read -r -p " Press Enter..." _ ;;
        r) rm -f "$MODE_FILE"
           echo " Reset done. You can keep the launch options (the game then starts untouched) or remove them."
           read -r -p " Press Enter..." _ ;;
        q) exit 0 ;;
    esac
done
