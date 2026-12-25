#!/usr/bin/env bash
# XeMFG XMX - summary of the offline ISA logs: upstream network port kernels (upstream_isa lines) and the mod's
# WMMA coopmat kernels (coopmat_isa lines). Prints one row per pipeline and a total per kernel family.
# Usage: bash xefg_upstream_isa_compare.sh upstream.log [mod.log]
set -u
summarize() {
    awk -v tag="$1" '
    function grab(key,   re) {
        re = "\"" key "\":\"[^\"]*\""
        if (match($0, re)) return substr($0, RSTART + length(key) + 4, RLENGTH - length(key) - 5)
        return ""
    }
    function stat(want,   i, c, n, v) {
        for (i = 1; i <= np; i++) {
            c = index(pairs[i], ":"); if (!c) continue
            n = tolower(substr(pairs[i], 1, c - 1)); v = substr(pairs[i], c + 1)
            if (n == want) return v + 0
        }
        return -1
    }
    index($0, tag " ") && index($0, "\"stats\":\"") {
        if (tag == "upstream_isa") { name = grab("name"); fam = grab("header") "/" grab("source") }
        else { name = grab("kernel"); fam = "mod/" grab("program"); if (match($0, /"stride":[0-9]+,"local_x":[0-9]+,"tile_h":[0-9]+/)) name = name " " substr($0, RSTART, RLENGTH) }
        wave = "?"; if (match($0, /"wave":[0-9]+/)) wave = substr($0, RSTART + 7, RLENGTH - 7)
        key = fam "|" name "|" wave; if (key in seen) next; seen[key] = 1
        np = split(grab("stats"), pairs, ", ")
        vg = stat("vgprs"); sg = stat("sgprs"); lds = stat("lds size"); scr = stat("scratch size")
        sv = stat("spilled vgprs"); ss = stat("spilled sgprs"); occ = stat("subgroups per simd"); ins = stat("instructions")
        spill = (sv > 0 || ss > 0 || scr > 0)
        printf "%-5s %-44s w%-2s vgpr=%-4d sgpr=%-4d lds=%-6d scratch=%-5d spillv=%-3d occ=%-2d instr=%d\n",
            spill ? "SPILL" : "ok", substr(name, 1, 44), wave, vg, sg, lds, scr, sv, occ, ins
        rows++; bad += spill
        cnt[fam]++; fspill[fam] += spill; if (vg > fmax[fam]) fmax[fam] = vg
        fvg[fam] += vg; if (occ >= 0) { focc[fam] += occ; fon[fam]++ }; if (!(fam in fmin) || occ < fmin[fam]) fmin[fam] = occ
    }
    END {
        print ""
        printf "%-40s %5s %6s %8s %8s %8s %8s\n", "family", "n", "spill", "vgpr_avg", "vgpr_max", "occ_avg", "occ_min"
        for (f in cnt) printf "%-40s %5d %6d %8.1f %8d %8.1f %8d\n", f, cnt[f], fspill[f], fvg[f] / cnt[f], fmax[f], fon[f] ? focc[f] / fon[f] : -1, fmin[f]
        print tag " pipelines with stats: " rows + 0 ", spilling: " bad + 0
    }' "$2"
}
up="${1:-}"; mod="${2:-}"
if [ -z "$up" ] || [ ! -f "$up" ]; then echo "Usage: bash $0 upstream.log [mod.log]"; exit 1; fi
grep -h 'coopmat_device' "$up" | head -n 1
echo "=== upstream network port kernels ==="
summarize upstream_isa "$up"
grep -h 'upstream_isa "name"' "$up" | grep '"error"' | sed 's/^/FAILED /'
if [ -n "$mod" ] && [ -f "$mod" ]; then
    echo
    echo "=== mod WMMA coopmat kernels ==="
    summarize coopmat_isa "$mod"
fi
