#!/usr/bin/env bash
# XeMFG XMX - RDNA 3 Linux: offline VGPR/scratch check of the Vulkan coopmat kernels. No game needed.
# Compiles every coopmat kernel the mod ships with the same settings the game uses (16x16x16, Wave32,
# workgroup 128/256, base + radv_reg sets and their flow/upskip variants) and reads the driver's statistics.
#
# Second check: dot fuse. Builds every XeFG Vulkan program with packed 4x8-bit dots as shipped and fused
# (OpSDotAccSat, the runtime's dot_fuse) and compares the driver's instruction/latency statistics.
#
# Put next to this script: xefg_coopmat_isa_offline (prebuilt), xefg_rdna3_linux_isa_stats.sh,
# and for a rebuild from source xefg_coopmat_isa_offline.cpp + vulkan/SpirvDotFuse.h.
# Run:  bash xefg_rdna3_linux_isa_offline.sh "/path/to/.../dlssg/xefg_mfg_programs/vulkan/coopmat"
# Then send the rdna3_isa_logs folder.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
dir="${1:-}"
if [ -z "$dir" ]; then
    dir="$(find "$here" "$HOME" -maxdepth 8 -type d -path '*xefg_mfg_programs/vulkan/coopmat' 2>/dev/null | head -n 1)"
fi
if [ -z "$dir" ] || [ ! -d "$dir" ]; then
    echo "Usage: bash $0 /path/to/xefg_mfg_programs/vulkan/coopmat"
    exit 1
fi
# Absolute path: dirname "." would stay "." and the dot-fuse step would scan coopmat instead of vulkan
dir="$(cd "$dir" && pwd)"
summary="$here/xefg_rdna3_linux_isa_stats.sh"
if [ ! -f "$summary" ]; then
    echo "xefg_rdna3_linux_isa_stats.sh is missing. Put it next to this script."
    exit 1
fi

tool="$here/xefg_coopmat_isa_offline"
"$tool" >/dev/null 2>&1
if [ "$?" -ne 2 ]; then
    # The prebuilt binary needs glibc 2.34 and libstdc++ from GCC 13; build from source otherwise
    src="$here/xefg_coopmat_isa_offline.cpp"
    if command -v g++ >/dev/null 2>&1 && [ -f "$src" ] && [ -f /usr/include/vulkan/vulkan_core.h ]; then
        echo "Building xefg_coopmat_isa_offline from source..."
        g++ -std=c++20 -O2 -I "$here" "$src" -ldl -o "$here/xefg_coopmat_isa_offline.local" || exit 1
        tool="$here/xefg_coopmat_isa_offline.local"
    else
        echo "The prebuilt tool does not run here, and g++ or the Vulkan headers (package vulkan-headers) are missing."
        exit 1
    fi
fi

out="$here/rdna3_isa_logs"
mkdir -p "$out"
n=$(( $(ls "$out"/*_offline.log 2>/dev/null | wc -l) + 1 ))
log="$out/${n}_offline.log"
echo "Compiling the coopmat kernels from: $dir"
"$tool" "$dir" > "$log" 2> "$out/${n}_offline_errors.txt"
rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then
    echo "The tool stopped (code $rc):"
    cat "$out/${n}_offline_errors.txt"
    echo "Send the rdna3_isa_logs folder anyway."
    exit 1
fi
grep -h 'coopmat_device\|coopmat_isa_offline' "$log"
echo
# The summary script copies the log into rdna3_isa_logs as N_isa.log and writes N_isa_summary.txt
XEFG_ISA_OFFLINE=1 bash "$summary" "$log" | tee "$out/${n}_offline_summary.txt"

spilling=$(grep -o 'spilling kernels   : [0-9]*' "$out/${n}_offline_summary.txt" | grep -o '[0-9]*$')
total=$(grep -o 'kernels with stats : [0-9]*' "$out/${n}_offline_summary.txt" | grep -o '[0-9]*$')
failed=$(grep -c 'coopmat_isa_offline "set"' "$log")
echo
if [ -z "${total:-}" ] || [ "${total:-0}" -eq 0 ]; then
    echo "DECISION: no statistics (driver without pipeline statistics?). Send the folder."
elif [ "${spilling:-0}" -eq 0 ]; then
    echo "DECISION: no VGPR spill in $total pipelines on this driver. Nothing to change for RDNA 3 here."
else
    echo "DECISION: $spilling of $total pipelines spill. Send the rdna3_isa_logs folder."
fi
[ "$failed" -gt 0 ] && echo "Note: $failed kernels did not compile (listed in the log)."
echo "Saved $log"

# Dot fuse: the XeFG programs sit one folder up from coopmat
progs="$(dirname "$dir")"
fuselog="$out/${n}_dotfuse.log"
echo
echo "Dot fuse check on: $progs"
"$tool" --dot-fuse "$progs" > "$fuselog" 2>> "$out/${n}_offline_errors.txt"
frc=$?
if [ "$frc" -ne 0 ] && [ "$frc" -ne 5 ]; then
    echo "The dot fuse step stopped (code $frc):"
    cat "$out/${n}_offline_errors.txt"
fi
grep -h 'dot_fuse_offline\|dot_fuse_total\|^DECISION' "$fuselog" | sed 's/^\[offline\] \[info\] //'
fusefail=$(grep -c 'dot_fuse_isa "program":"[^"]*","error"' "$fuselog")
[ "$fusefail" -gt 0 ] && echo "Note: $fusefail programs did not compile (listed in the log)."
echo "Saved $fuselog"
