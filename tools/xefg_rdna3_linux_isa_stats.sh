#!/usr/bin/env bash
# XeMFG XMX - RDNA 3 Vulkan coopmat ISA statistics on Linux (RADV), build 484+.
# 1. Steam launch options:  XEFG_VK_ISA_STATS=1 %command%
# 2. Network path = WMMA (model 16), FG 3x, play 30 seconds, close the game.
# 3. Run: bash xefg_rdna3_linux_isa_stats.sh "/path/to/dlssg_to_xefg_intel_is_better.log"
# 4. Remove XEFG_VK_ISA_STATS=1 from the launch options, send the rdna3_isa_logs folder.
set -u
log="${1:-}"
if [ -z "$log" ] || [ ! -f "$log" ]; then
    echo "Usage: bash $0 /path/to/dlssg_to_xefg_intel_is_better.log"
    exit 1
fi
out="$(dirname "$0")/rdna3_isa_logs"
mkdir -p "$out"
n=$(( $(ls "$out"/*_isa.log 2>/dev/null | wc -l) + 1 ))
name="${n}_isa"
cp -f "$log" "$out/$name.log"

{
    route=$(grep 'coopmat_route_vk ' "$log" | tail -n 1)
    echo "route : ${route:-NO coopmat_route_vk line}"
    grep 'coopmat_isa ' "$log" | grep '"stats":"' | awk '
    {
        kernel = "?"; wave = "?"; flow = ""; stats = ""
        if (match($0, /"kernel":"[^"]*"/)) kernel = substr($0, RSTART + 10, RLENGTH - 11)
        if (match($0, /"wave":[0-9]+/)) wave = substr($0, RSTART + 7, RLENGTH - 7)
        if (match($0, /"flow_lds":"[^"]*"/)) flow = substr($0, RSTART + 12, RLENGTH - 13)
        if (match($0, /"stats":"[^"]*"/)) stats = substr($0, RSTART + 9, RLENGTH - 10)
        program = "?"; shape = ""
        if (match($0, /"program":"[^"]*"/)) program = substr($0, RSTART + 11, RLENGTH - 12)
        if (match($0, /"stride":[0-9]+,"local_x":[0-9]+,"tile_h":[0-9]+/)) {
            split(substr($0, RSTART, RLENGTH), sv, /[:,]/)
            shape = "s" sv[2] " x" sv[4] " h" sv[6]
        }
        kernel = kernel " " shape
        key = program "|" kernel "|" wave "|" flow
        if (key in seen) next
        seen[key] = 1
        vgpr = "?"; spill = 0; detail = ""
        np = split(stats, pairs, ", ")
        for (i = 1; i <= np; i++) {
            c = index(pairs[i], ":")
            if (!c) continue
            name = substr(pairs[i], 1, c - 1); value = substr(pairs[i], c + 1)
            lname = tolower(name)
            if (lname ~ /vgpr/ && lname !~ /spill|avail|max/ && vgpr == "?") vgpr = value
            if (lname ~ /scratch|spill/) {
                detail = detail " " name "=" value
                if (value + 0 > 0) spill++
            }
        }
        rows++
        if (spill) bad++
        printf "%-5s %-36s wave=%-3s vgpr=%-4s %s%s\n", (spill ? "SPILL" : "ok"), kernel, wave, vgpr, flow, detail
    }
    END {
        print "kernels with stats : " rows + 0
        print "spilling kernels   : " bad + 0
    }'
    if [ -z "$route" ]; then
        echo "VERDICT: the Vulkan coopmat route did not start (Network path WMMA? model 16?)"
    elif ! printf '%s' "$route" | grep -q '"isa_stats":true'; then
        echo "VERDICT: the driver did not expose pipeline statistics (isa_stats false)"
    elif ! grep 'coopmat_isa ' "$log" | grep -q '"stats":"'; then
        echo "VERDICT: no coopmat_isa lines (launch option not applied?)"
    fi
} | tee "$out/${name}_summary.txt"
echo
[ -n "${XEFG_ISA_OFFLINE:-}" ] || echo "Saved $out/$name.log and ${name}_summary.txt. Remove the launch option, then send the folder."
