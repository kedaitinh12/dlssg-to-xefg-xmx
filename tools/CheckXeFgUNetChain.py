#!/usr/bin/env python3
"""Verify compiled U-Net chain DXIL shaders and manifests produced by GenerateXeFgUNetChain.ps1."""
import argparse
import csv
import hashlib
from pathlib import Path

REQUIRED_HELPERS = (
    "PortRepackUNet.dxil",
    "PortRepackUNetParams.dxil",
    "PortUNetUp.dxil",
    "PortUNetUpTex.dxil",
    "PortUNetUpQuad.dxil",
    "PortUNetUpTexQuad.dxil",
    "PortUNetDown.dxil",
    "PortUNetUpscale.dxil",
    "WaveMatrixSelfTest_rdna4.dxil",
    "WaveMatrixSelfTest_rdna3.dxil",
    "PortVerifySnapUNet.dxil",
    "PortVerifyCmpUNet.dxil",
)


def check_dxbc(path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) < 32 or data[:4] != b"DXBC":
        raise ValueError(f"Invalid DXIL/DXBC container: {path}")
    return data


def check_backend(backend_dir: Path) -> int:
    manifest = backend_dir / "unet_chain.tsv"
    if not manifest.exists():
        raise ValueError(f"Missing manifest: {manifest}")
    seen = set()
    unique_files = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (int(row["size_class"]), int(row["step"]))
            if key in seen:
                raise ValueError(f"Duplicate entry {key} in {manifest}")
            seen.add(key)
            fname = row["file"]
            fpath = backend_dir / fname
            data = check_dxbc(fpath)
            if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"].lower():
                raise ValueError(f"Size/SHA-256 mismatch for {fpath}")
            unique_files.add(fname)
    expected = {(sc, step) for sc in range(3) for step in range(12)}
    if seen != expected:
        raise ValueError(f"Incomplete manifest {manifest}: got {len(seen)}/36 entries")
    if backend_dir.name != "linalg":
        check_dxbc(backend_dir / "unet_first.dxil")
    return len(unique_files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unet_chain_dir", type=Path)
    parser.add_argument("--backends", nargs="+", default=["amd_ext", "amd_ext_rdna3"])
    args = parser.parse_args()

    try:
        for h in REQUIRED_HELPERS:
            check_dxbc(args.unet_chain_dir / h)
        for b in args.backends:
            bdir = args.unet_chain_dir / b
            if not bdir.exists():
                raise ValueError(f"Missing backend directory: {bdir}")
            n = check_backend(bdir)
            print(f"OK: unet_chain/{b} verified ({n} unique DXILs, 3x12 manifest)")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
