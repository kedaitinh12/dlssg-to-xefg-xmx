#!/usr/bin/env python3
# Unpacks the SPIR-V kernels of upstream dlssg-to-xefg's generated shader headers (ShaderPack / build.py lz_pack)
# into <out>/<header>/<name>.spv plus <out>/manifest.tsv (name, header, kind, lanes, source, defines).
# Usage: extract_upstream_spirv.py <upstream src/shaders> <out> [Header.h ...]
import re, sys, struct, pathlib

def lz_decode(data, out_size):
    out = bytearray(); i = 0
    def count():
        nonlocal i
        v = 0; shift = 0
        while i < len(data) and shift < 35:
            b = data[i]; i += 1
            v |= (b & 127) << shift
            if b < 128: return v
            shift += 7
        raise ValueError("broken count")
    while True:
        lit = count(); out += data[i:i+lit]; i += lit
        length = count()
        if not length:
            if len(out) != out_size or i != len(data): raise ValueError("size mismatch")
            return bytes(out)
        dist = count()
        for _ in range(length): out.append(out[-dist])

def parse(path):
    text = pathlib.Path(path).read_text()
    arrays = {}  # name -> (size, comment)
    last_comment = ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("//"): last_comment = s[2:].strip(); continue
        m = re.match(r"alignas\(4\) inline uint8_t (\w+)\[(\d+)\];", s)
        if m: arrays[m.group(1)] = (int(m.group(2)), last_comment)
    pm = re.search(r"inline constexpr uint8_t (\w+Packed)\[\] = \{(.*?)\};", text, re.S)
    packed = bytes(int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]{2})", pm.group(2)))
    em = re.search(r"inline constexpr ShaderPack::Entry \w+\[\] = \{(.*?)\};", text, re.S)
    order = re.findall(r"\{\s*(\w+),\s*sizeof", em.group(1))
    total = sum(arrays[n][0] for n in order)
    blob = lz_decode(packed, total)
    out = []; at = 0
    for n in order:
        size, comment = arrays[n]; out.append((n, blob[at:at+size], comment)); at += size
    return out

def main():
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    headers = sys.argv[3:] or ["PortCoopRdna3.h", "PortCoop.h", "PortDot.h"]
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in headers:
        sub = dst / pathlib.Path(h).stem; sub.mkdir(exist_ok=True)
        for name, data, comment in parse(src / h):
            if len(data) < 20 or struct.unpack_from("<I", data)[0] != 0x07230203: continue  # SPIR-V only
            (sub / f"{name}.spv").write_bytes(data)
            src_file = comment.split()[0] if comment.endswith("") and comment else ""
            defines = " ".join(t for t in comment.split() if t.startswith("-D"))
            lanes = re.search(r"-DLANES=(\d+)", comment)
            kind = "dot" if "Dot" in name else "coop"
            rows.append((name, pathlib.Path(h).stem, kind, lanes.group(1) if lanes else "32", src_file, defines))
    with open(dst / "manifest.tsv", "w") as f:
        f.write("name\theader\tkind\tlanes\tsource\tdefines\n")
        for r in rows: f.write("\t".join(r) + "\n")
    print(f"{len(rows)} SPIR-V kernels -> {dst}")

if __name__ == "__main__":
    main()
