#!/usr/bin/env bash
# XeMFG XMX - RDNA 2 on Linux (Proton + RADV): Vulkan dot fuse A/B (build 476+)
#
# For VULKAN games only. DX12 games on RDNA 2 do not use the code this tests.
# Put this file next to dlssg_to_xefg_intel_is_better.dll and make it executable (chmod +x).
# Set the game's Steam launch options ONCE to:
#     "/full/path/to/xefg_rdna2_linux_vk_dot_fuse_ab_test.sh" %command%
# Then run the script from a terminal (no arguments) for the menu.
# With arguments it is the launch wrapper: it sets the variables of the chosen run and starts the game.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/dlssg_to_xefg_intel_is_better.log"
OUT="$HERE/rdna2_linux_dot_fuse_logs"
MODE_FILE="$HERE/.xefg_rdna2_dot_fuse_mode"

# ---------------- launch wrapper ----------------
if [ "$#" -gt 0 ]; then
    mode="$(cat "$MODE_FILE" 2>/dev/null)"
    case "$mode" in
        run1_fuse_on|run3_fuse_on_again)
            export XEFG_GPU_PROFILER=1
            unset XEFG_VK_FUSE_DOTS
            ;;
        run2_fuse_off)
            export XEFG_GPU_PROFILER=1
            export XEFG_VK_FUSE_DOTS=0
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
    read -r -p "Image  C = clean  or  G = ghosting/trails/broken ? " result
    case "${result,,}" in c) tag=clean ;; g) tag=ghost ;; *) tag=unknown ;; esac
    n=$(( $(wc -l < "$OUT/results.txt" 2>/dev/null || echo 0) + 1 ))
    name="${n}_${run}_${fps}fps_${tag}"
    cp -f "$LOG" "$OUT/$name.log"

    local build xvk="no" fuse="none" progs pairs netpath gput lastgt vkhooks="on"
    build="$(grep -m1 -o 'Session: build [A-Za-z]* [0-9]* [0-9]* [0-9:]*' "$LOG" | sed 's/Session: build //')"
    [ -n "$build" ] || build="unknown"
    has 'VulkanHooks is off' && vkhooks="OFF"
    has 'device ready:' && xvk="yes"
    has 'dot_fuse "state":"on"' && fuse="on"
    has '"reason":"env_off"' && fuse="off_env"
    has '"reason":"not_accelerated"' && fuse="NOT_ACCELERATED"
    has '"reason":"not_amd"' && fuse="NOT_AMD"
    progs="$(count_lines 'dot+add pairs')"
    pairs="$(grep -F 'dot+add pairs' "$LOG" | sed 's/.* fused \([0-9]*\) dot+add pairs.*/\1/' | awk '{s+=$1} END {print s+0}')"
    netpath="$(grep -F 'Network path:' "$LOG" | tail -1 | sed 's/.*Network path: //')"
    [ -n "$netpath" ] || netpath="-"
    gput="$(grep -F 'GPU time (60-frame avg)' "$LOG" 2>/dev/null | grep -F 'api=vulkan' | wc -l | tr -d ' ')"
    lastgt="$(grep -F 'GPU time (60-frame avg)' "$LOG" 2>/dev/null | grep -F 'api=vulkan' | tail -1 | sed 's/.*avg): \([0-9.]*\) ms.*/\1/')"
    [ -n "$lastgt" ] || lastgt="-"

    echo "$name  build=$build vulkan_hooks=$vkhooks xvk=$xvk fuse=$fuse fused_programs_logged=$progs fused_pairs_logged=$pairs gpu_time_lines=$gput last_gpu_ms=$lastgt path=\"$netpath\"" >> "$OUT/results.txt"
    echo
    echo " Saved $name"
    echo "   build          : $build"
    echo "   Vulkan hooks   : $vkhooks"
    echo "   xvk device     : $xvk"
    echo "   dot fuse       : $fuse"
    echo "   fused (logged) : $progs programs, $pairs pairs"
    echo "   Network path   : $netpath"
    echo "   GPU time lines : $gput  (last: $lastgt ms per real frame)"
    [ "$vkhooks" = "OFF" ] && echo " WARNING: VulkanHooks is off in OptiScaler.ini. Set VulkanHooks=true and redo."
    [ "$xvk" = "no" ] && echo " WARNING: no Vulkan frame generation device in the log. Is this a Vulkan game? This test does not apply to DX12 games."
    [ "$fuse" = "none" ] && [ "$xvk" = "yes" ] && echo " WARNING: no dot_fuse line. The mod is older than build 476 - update it and redo."
    [ "$fuse" = "NOT_ACCELERATED" ] && echo " NOTE: your driver does not report accelerated dot accumulate, so fuse stays off. Nothing more to test - send this log."
    if [ "$run" = "run2_fuse_off" ]; then
        [ "$fuse" = "off_env" ] || echo " WARNING: XEFG_VK_FUSE_DOTS=0 did not reach the game. Check the launch options and redo run 2."
    else
        [ "$fuse" = "off_env" ] && echo " WARNING: the OFF variable was still set. Choose the run number again and redo."
    fi
    [ "$gput" = "0" ] && echo " WARNING: no GPU time lines - the launch options are probably not set to this script. Fix them and redo."
    echo
    echo " When all 3 runs are saved, press R, then send the \"rdna2_linux_dot_fuse_logs\" folder (zip it)."
}

while true; do
    clear
    echo "============================================================"
    echo " XeMFG XMX - RDNA 2 on Linux: Vulkan dot fuse A/B"
    echo "============================================================"
    echo " Proton + RADV, VULKAN game (not DX12), VulkanHooks=true,"
    echo " FG 3x, same spot and settings for every run."
    echo " Steam launch options must be:  \"$HERE/$(basename "$0")\" %command%"
    echo
    echo " Current run: $(cat "$MODE_FILE" 2>/dev/null || echo none)"
    echo
    echo "   1  Run 1: dot fuse ON  (default)"
    echo "   2  Run 2: dot fuse OFF (XEFG_VK_FUSE_DOTS=0)"
    echo "   3  Run 3: dot fuse ON  again (repeat of run 1)"
    echo
    echo "   S  Save the run you just played"
    echo "   R  Reset (normal play, no test variables)"
    echo "   Q  Quit"
    echo
    echo " Do 1, 2, 3 in this order. Press S after EVERY run."
    echo
    read -r -p "Choose: " choice
    case "${choice,,}" in
        1|2|3)
            case "$choice" in
                1) echo run1_fuse_on > "$MODE_FILE" ;;
                2) echo run2_fuse_off > "$MODE_FILE" ;;
                3) echo run3_fuse_on_again > "$MODE_FILE" ;;
            esac
            echo
            echo " Set. NOW:"
            echo "  1. Start the game from Steam (FG 3x) and go to the test spot."
            echo "  2. Wait 20 s (the first start after an update may stutter while shaders compile),"
            echo "     then stand still for 60 s, camera moving only a little."
            echo "     Note the FPS. Watch for ghosting, trails or broken frames."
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
