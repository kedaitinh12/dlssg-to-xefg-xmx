#!/usr/bin/env python3
"""Extract the 6 RDNA 2 1440p SPIR-V network kernels from Delta-FG's DeltaNetworks.h (GPL-3.0).

DeltaUNetLayer0 is intentionally skipped (relies on robustImageAccess2, ~5 us gain).
Usage: python3 tools/ExtractDeltaNetworks.py <path/to/DeltaNetworks.h> [out_dir]
"""
import hashlib
import re
import sys
from pathlib import Path

KERNELS = [
    ("DeltaCoarseStride2", 22156, "c9d355dbb5a97218"),
    ("DeltaRefineStride2", 19556, "be69aed2df7879f4"),
    ("DeltaRefineConv",    22140, "219b3bb56de907c9"),
    ("DeltaUNetLayer7",    21476, "c2d6db2c41ad0efa"),
    ("DeltaUNetLayer9",    21444, "88e507c275630105"),
    ("DeltaUNetLayer11",   20236, "097438669c856a49"),
]

def extract(header_path: Path, out_dir: Path) -> None:
    text = header_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_bytes, expected_prefix in KERNELS:
        m = re.search(rf"inline constexpr uint8_t {name}\[\]\s*=\s*\{{([^}}]+)\}};", text, re.S)
        if not m:
            raise SystemExit(f"ERROR: array {name} not found in {header_path}")
        raw = bytes(int(tok, 0) for tok in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1)))
        sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != expected_bytes:
            raise SystemExit(f"ERROR: {name} size {len(raw)} != expected {expected_bytes}")
        if not sha.startswith(expected_prefix):
            raise SystemExit(f"ERROR: {name} sha256 {sha} does not start with {expected_prefix}")
        dest = out_dir / f"{name}.spv"
        dest.write_bytes(raw)
        print(f"ok  {dest.name:24s} {len(raw):6d} B  sha256:{sha[:16]}")

def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: ExtractDeltaNetworks.py <DeltaNetworks.h> [out_dir]", file=sys.stderr)
        return 2
    header = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path("third_party/delta_fg/networks")
    extract(header, out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
