#!/usr/bin/env python3
"""Checks in dxc's listings of the D3D12 warp shaders that the cell of a pixel is worked out in XeFG's order.

XeFG has floor((inverse size * position) * cells + jitter). dxc -O3 may turn a * b * c into (a * c) * b, and where the output is
exactly 1.5 times the motion vectors a pixel right between two of them then takes the other one.
The sum has to be precise as well: without it the driver may do the same (WARP does).

python3 tools/CheckDxilOrder.py <listing.txt>...      (a listing: dxc ... without -Fo, or dxc -dumpbin)
"""
import re
import sys


def definitions(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*(%[\w.]+) = (.*)", line)
        if m:
            out[m[1]] = m[2]
    return out


def main():
    bad = 0
    for path in sys.argv[1:]:
        d = definitions(path)

        def product(v):
            m = re.match(r"fmul(?: [a-z]+)* float ([^,]+), ([^,\s]+)", d.get(v, ""))
            return (m[1], m[2]) if m else None

        def uniform(v, depth=0):
            """Only from the constants: nothing of the thread's place in it"""
            r = d.get(v)
            if r is None:
                return True
            if "threadId" in r or "groupId" in r or depth > 12:
                return False
            if "cbufferLoad" in r:
                return True
            return all(uniform(x, depth + 1) for x in re.findall(r"%[\w.]+", r))

        good = wrong = 0
        for r in d.values():
            m = re.search(r"unary\.f32\(i32 27, float (%[\w.]+)", r)
            if not m:
                continue
            add = re.match(r"fadd(?: [a-z]+)* float ([^,]+), ([^,\s]+)", d.get(m[1], ""))
            if not add:
                continue
            for term in add.groups():
                p = product(term)
                if not p or uniform(term):
                    continue
                # one side has the position. (uniform * uniform) * position is the wrong order
                for a, b in (p, p[::-1]):
                    if not uniform(a) and uniform(b):
                        if product(b):
                            wrong += 1
                            print(f"{path}: floor of {m[1]}: ({b} = {d[b]}) first")
                        elif product(a):
                            if " fast " in d[m[1]]:
                                wrong += 1
                                print(f"{path}: floor of {m[1]}: not precise, a driver may swap its products")
                            else:
                                good += 1
        print(f"{path}: {good} in XeFG's order, {wrong} not")
        if wrong or not good:
            bad += 1
    return 1 if bad else 0


sys.exit(main())
