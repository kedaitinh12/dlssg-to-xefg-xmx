#!/usr/bin/env python3
"""Reject missing, duplicate or corrupted cooperative-matrix kernels and program aliases."""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
from GenerateXeFgCoopMat import KERNELS, LEAN, UNROLLED


def validate_spirv(path, digest, size):
    data = path.read_bytes()
    if len(data) < 20 or len(data) % 4 or struct.unpack_from('<I', data)[0] != 0x07230203:
        raise ValueError(f'{path.name}: invalid SPIR-V header or length')
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'{path.name}: size or SHA-256 mismatch')


FLOW_KERNELS = [row for row in KERNELS if row[1] == 2]
UPSKIP_CACHE_KERNELS = [row for row in KERNELS if row[1] == 1 and row[2] <= 2]


def check(root, kernels=KERNELS, expected_counts=(16, 17)):
    expected = {row[0] for row in kernels}
    expected_aliases = {prog: (row[0], row[1], row[2], row[3], row[7], row[8])
                        for row in kernels for prog in row[-1]}
    if len(expected) != expected_counts[0] or len(expected_aliases) != expected_counts[1]:
        raise ValueError('unexpected kernel or program count')
    rows = {}
    for line in (root / 'coopmat_layers.tsv').read_text(encoding='utf-8').splitlines():
        name, digest, size = line.split()
        if name in rows or name not in expected:
            raise ValueError(f'unexpected or duplicate kernel: {name}')
        rows[name] = (digest, int(size))
    if set(rows) != expected:
        raise ValueError(f'missing kernels: {sorted(expected - set(rows))}')
    for name, (digest, size) in rows.items():
        validate_spirv(root / f'{name}.spv', digest, size)
    seen = set()
    with (root / 'coopmat_programs.tsv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames != ['program','kernel','family','in','out','tile_h','grid_z','bytes','sha256']:
            raise ValueError('invalid program manifest header')
        for row in reader:
            prog, kernel = row['program'], row['kernel']
            info = (kernel, *(int(row[key]) for key in ('family','in','out','tile_h','grid_z')))
            if prog in seen or expected_aliases.get(prog) != info:
                raise ValueError(f'unexpected or duplicate alias: {prog}')
            digest, size = rows[kernel]
            if (row['sha256'], int(row['bytes'])) != (digest, size):
                raise ValueError(f'{prog}: alias manifest does not match kernel')
            validate_spirv(root / f'{prog}.spv', digest, size)
            seen.add(prog)
    if seen != set(expected_aliases):
        raise ValueError(f'missing aliases: {sorted(set(expected_aliases) - seen)}')
    print(f'OK: {len(rows)} cooperative-matrix kernels and {len(seen)} aliases, sizes and SHA-256 verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    try:
        check(args.directory)
        xmx_dir = args.directory / 'xmx_8x8x32'
        if xmx_dir.is_dir():
            check(xmx_dir)
        for sub in ('radv_reg', 'gfx12_reg', 'k32_16x16x32'):
            sub_dir = args.directory / sub
            if sub_dir.is_dir():
                check(sub_dir)
        unrolled = args.directory / UNROLLED
        for sub_dir in (unrolled, unrolled / 'gfx12_reg', unrolled / 'k32_16x16x32'): # these have to be there
            check(sub_dir)
        for sub_dir in (args.directory, unrolled):
            check(sub_dir / 'gfx12_reg' / 'lean', [row for row in KERNELS if row[0] in LEAN], (2, 2))
        for base_dir in (args.directory, args.directory / 'radv_reg', args.directory / 'gfx12_reg'):
            for flow_sub in ('flow_sw', 'flow_swgt', 'flow_ss'):
                flow_dir = base_dir / flow_sub
                if flow_dir.is_dir():
                    check(flow_dir, FLOW_KERNELS, (5, 6))
            for th_val in (4, 16):
                flow_th_dir = base_dir / f'flow_th{th_val}'
                if flow_th_dir.is_dir():
                    th_kernels = [
                        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], th_val, r[8], r[9], r[10], r[11])
                        for r in FLOW_KERNELS
                    ]
                    check(flow_th_dir, th_kernels, (5, 6))
            upskip_dir = base_dir / 'upskip_cache'
            if upskip_dir.is_dir():
                check(upskip_dir, UPSKIP_CACHE_KERNELS, (2, 2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'error: {exc}\n')
