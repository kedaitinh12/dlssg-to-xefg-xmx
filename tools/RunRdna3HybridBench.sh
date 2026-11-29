#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$DIR/rdna3_hybrid_bench_report.txt"
if [[ ! -x "$DIR/xefg_rdna3_hybrid_bench" ]]; then
    echo "[ERROR] xefg_rdna3_hybrid_bench not found next to this script." >&2
    exit 1
fi
echo "Running XeFG RDNA 3 Offline Hybrid Benchmark (DP4a vs CoopMat WMMA)..."
"$DIR/xefg_rdna3_hybrid_bench" "$DIR/xefg_mfg_programs/vulkan" | tee "$OUT"
echo
echo "Report saved to: $OUT"
