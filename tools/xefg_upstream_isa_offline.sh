#!/usr/bin/env bash
# XeMFG XMX - RDNA 3/4 Linux: offline VGPR / spill / occupancy of upstream dlssg-to-xefg's network port kernels
# (PortConv*, PortUNetConv*, PortRefineIn, PortUNetUp: RDNA3 coopmat, generic coopmat, dot) next to the mod's WMMA
# coopmat kernels, on your own driver. No game runs and nothing is installed.
# Run:  bash xefg_upstream_isa_offline.sh ["/path/to/.../dlssg/xefg_mfg_programs/vulkan/coopmat"]
# The mod path is optional (without it only the upstream kernels are measured). Then send the upstream_isa_logs folder.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/upstream_isa_logs"
mkdir -p "$out"
tool="$here/xefg_coopmat_isa_offline"
"$tool" >/dev/null 2>&1
if [ "$?" -ne 2 ]; then
    # The prebuilt binary needs glibc 2.34 and libstdc++ from GCC 13; build from source otherwise
    if command -v g++ >/dev/null 2>&1 && [ -f /usr/include/vulkan/vulkan_core.h ]; then
        echo "Building xefg_coopmat_isa_offline from source..."
        g++ -std=c++20 -O2 -I "$here" "$here/xefg_coopmat_isa_offline.cpp" -ldl -o "$here/xefg_coopmat_isa_offline.local" || exit 1
        tool="$here/xefg_coopmat_isa_offline.local"
    else
        echo "The prebuilt tool does not run here, and g++ or the Vulkan headers (package vulkan-headers) are missing."
        exit 1
    fi
fi
n=$(( $(ls "$out"/*_upstream.log 2>/dev/null | wc -l) + 1 ))
up="$out/${n}_upstream.log"
echo "Compiling $(($(wc -l < "$here/upstream_spirv/manifest.tsv") - 1)) upstream kernels (1-3 minutes)..."
"$tool" --raw "$here/upstream_spirv" > "$up" 2> "$out/${n}_upstream_errors.txt"
rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then
    echo "The tool stopped (code $rc):"; cat "$out/${n}_upstream_errors.txt"
    echo "Send the upstream_isa_logs folder anyway."; exit 1
fi

mod=""
dir="${1:-}"
[ -z "$dir" ] && dir="$(find "$here" "$HOME" -maxdepth 8 -type d -path '*xefg_mfg_programs/vulkan/coopmat' 2>/dev/null | head -n 1)"
if [ -n "$dir" ] && [ -d "$dir" ]; then
    mod="$out/${n}_mod.log"
    echo "Compiling the mod's coopmat kernels from: $dir"
    "$tool" "$dir" > "$mod" 2> "$out/${n}_mod_errors.txt"
else
    echo "Mod coopmat folder not found: measuring the upstream kernels only."
fi
bash "$here/xefg_upstream_isa_compare.sh" "$up" $mod > "$out/${n}_summary.txt"
cat "$out/${n}_summary.txt"
echo
grep -h 'upstream_isa_offline' "$up"
total=$(grep -o 'upstream_isa pipelines with stats: [0-9]*' "$out/${n}_summary.txt" | grep -o '[0-9]*$')
if [ "${total:-0}" -eq 0 ]; then
    echo "DECISION: no statistics for the upstream kernels. Send the folder."
else
    echo "DECISION: measured $total upstream pipelines$([ -n "$mod" ] && echo " and the mod's kernels"). Send the upstream_isa_logs folder."
fi
