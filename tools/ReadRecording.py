#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Reads what a game gave frame generation, as this mod's menu records it ("Record 8 frames", src/recording/Recording.h) or the tool whose layout of the files
that is, and writes it out for tests/end_to_end/recording.cpp, which has this mod generate frames of it. Written by the layout's description.

    python tools/ReadRecording.py info RECORDING
    python tools/ReadRecording.py export RECORDING FOLDER [--from 0] [--count 24] [--crop 1280x720] [--every 2]

With --every 2 only every second of the game's frames is given, and the ones between are what the generated frames should have been. The motion
vectors of the two steps are put together for that. Needs numpy, and zstandard, Python 3.14 or the zstd program where the recording is compressed.
"""
import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

UNORM, FP16, FP32 = 0, 1, 2
TILE, CHUNK = 8, 32  # texels across a tile, tiles in a chunk


def unzstd(data: bytes, size: int) -> bytes:
    try:
        from compression import zstd  # Python 3.14
        return zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    except ImportError:
        pass
    if not shutil.which("zstd"):
        raise RuntimeError("the recording is compressed: install zstandard (pip install zstandard) or the zstd program")
    return subprocess.run(["zstd", "-d", "-c"], input=data, capture_output=True, check=True).stdout


class Texture:
    def __init__(self, entry: dict):
        self.role = entry.get("role") or entry["name"]
        self.format = entry["vk_format"]
        self.width, self.height, self.channels = entry["width"], entry["height"], entry["channels"]
        kinds = entry["kinds"] if isinstance(entry["kinds"], list) else [entry["kinds"] >> (8 * c) & 0xFF for c in range(self.channels)]
        self.kinds = [(k >> 5, 32 if k >> 5 == FP32 else 16 if k >> 5 == FP16 else max(k & 31, 1)) for k in kinds[:self.channels]]
        self.reference, self.table = entry.get("reference"), entry["table"]
        self.across, self.down = (self.width + TILE - 1) // TILE, (self.height + TILE - 1) // TILE


def fields(words: np.ndarray, first: np.ndarray, bits: int) -> np.ndarray:
    """64 numbers of so many bits each, from each of these words on."""
    if bits == 0:
        return np.zeros((len(first), 64), np.uint64)
    at = np.arange(64, dtype=np.int64) * bits
    here = first[:, None] + (at >> 5)[None, :]
    low = words[here].astype(np.uint64)
    high = words[np.minimum(here + 1, len(words) - 1)].astype(np.uint64)
    return ((low | high << np.uint64(32)) >> (at & 31).astype(np.uint64)[None, :]) & np.uint64((1 << bits) - 1)


def residuals(words: np.ndarray, t: Texture, coding: int) -> np.ndarray:
    """[tiles down, tiles across, channels, 64], still zigzagged."""
    chunks = (t.across + CHUNK - 1) // CHUNK
    tiles = np.minimum(CHUNK, t.across - np.arange(chunks) * CHUNK)
    out = np.zeros((t.down * t.across * t.channels, 64), np.uint64)
    table = words[t.table:t.table + 2 * chunks * t.down].astype(np.int64)
    row_entries = t.across * t.channels
    begins, heads, counts = [], [], []
    for n in range(chunks * t.down):
        row, column = divmod(n, chunks)
        count = int(tiles[column]) * t.channels
        first = int(table[2 * n])
        heads.append(np.frombuffer(words[first:first + (count + 3) // 4].tobytes(), np.uint8)[:count])
        begins.append((row * row_entries + column * CHUNK * t.channels, first))
        counts.append(count)
    for (to, first), head in zip(begins, heads):
        count = len(head)
        b, flagged = (head & 0x7F).astype(np.int64), (head & 0x80) != 0
        if coding == 1:
            b, flagged = head.astype(np.int64), np.zeros(count, bool)
        width = b + flagged
        at = first + (count + 3) // 4 + 2 * np.concatenate([[0], np.cumsum(width)])
        values = np.empty((count, 64), np.uint64)
        for w in np.unique(width):
            of = np.flatnonzero(width == w)
            values[of] = fields(words, at[of], int(w))
        if flagged.any():
            which = np.flatnonzero(flagged)
            more = np.frombuffer(words[at[-1]:at[-1] + (len(which) + 3) // 4].tobytes(), np.uint8)[:len(which)].astype(np.int64)
            low = values[which]
            flag = (low >> b[which].astype(np.uint64)[:, None]) & np.uint64(1)
            low &= (np.uint64(1) << b[which].astype(np.uint64)[:, None]) - np.uint64(1)
            entry, place = np.nonzero(flag)  # in the order they are stored in
            bits = more[entry]
            begin = np.concatenate([[0], np.cumsum(bits)])[:-1] + 32 * (int(at[-1]) + (len(which) + 3) // 4)
            word = begin >> 5
            two = words[np.minimum(word, len(words) - 1)].astype(np.uint64) | words[np.minimum(word + 1, len(words) - 1)].astype(np.uint64) << np.uint64(32)
            above = (two >> (begin & 31).astype(np.uint64)) & ((np.uint64(1) << bits.astype(np.uint64)) - np.uint64(1))
            low[entry, place] |= above << b[which][entry].astype(np.uint64)
            values[which] = low
        out[to:to + count] = values
    return out.reshape(t.down, t.across, t.channels, 64)


def codes(words: np.ndarray, t: Texture, coding: int, reference: np.ndarray | None) -> np.ndarray:
    """[height, width, channels] integers of the channels' widths."""
    z = residuals(words, t, coding)
    r = (z >> np.uint64(1)).astype(np.int64) ^ -(z & np.uint64(1)).astype(np.int64)
    r = r.reshape(t.down, t.across, t.channels, TILE, TILE).transpose(0, 3, 1, 4, 2).reshape(t.down * TILE, t.across * TILE, t.channels)
    r = r[:t.height, :t.width]
    if reference is not None:
        v = r + reference[..., :t.channels]
    elif coding == 1:
        r = r.copy()
        r[:, 0] = np.cumsum(r[:, 0], axis=0)
        v = np.cumsum(r, axis=1)
    else:
        v = np.cumsum(r, axis=1)
        for y in range(0, t.height, TILE):
            v[y:y + TILE] = np.cumsum(v[y:y + TILE], axis=0)
    return v & np.array([(1 << bits) - 1 for _, bits in t.kinds], np.int64)


def numbers(code: np.ndarray, kind: int, bits: int) -> np.ndarray:
    """A channel as floats: UNORM from 0 to 1."""
    if kind == UNORM:
        return (code / ((1 << bits) - 1)).astype(np.float32)
    top = 1 << (bits - 1)
    raw = np.where(code & top, code ^ top, code ^ ((1 << bits) - 1))
    return raw.astype(np.uint16).view(np.float16).astype(np.float32) if kind == FP16 else raw.astype(np.uint32).view(np.float32)


class Recording:
    INDEX = struct.Struct("<4sIQQQqIffIfI")

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.about = json.loads((self.folder / "record.json").read_text(encoding="utf-8"))
        name = self.about.get("format", "")
        if "-record-" not in name or not name.rsplit("-", 1)[1].isdigit():
            raise ValueError(f"{folder} isn't a recording")
        self.version = int(name.rsplit("-", 1)[1])
        self.coding = self.about.get("coding", 1 if self.version < 3 else 3)
        if self.version > 4 or self.coding not in (1, 3):
            raise ValueError(f"{name} with coding {self.coding} isn't known here")
        self.feature = self.about.get("feature", "fg")
        self.textures = {t.role: t for t in map(Texture, self.about["textures"])}
        index = (self.folder / "frames.idx").read_bytes()
        self.frames = [self.INDEX.unpack_from(index, at) for at in range(0, len(index) - self.INDEX.size + 1, self.INDEX.size)]
        if any(f[0] != b"NRI1" for f in self.frames):
            raise ValueError("frames.idx is broken")
        self.data = open(self.folder / "frames.bin", "rb")
        self.calls: dict[int, list[dict]] = {}
        names, matrices = self.about.get("parameters", []), self.about.get("matrices", [])
        head, size = struct.Struct("<4sIIIQq"), 32 + 12 * len(names) + 68 * len(matrices)
        params = (self.folder / "params.bin").read_bytes()
        for at in range(0, len(params) - size + 1, size):
            magic, index_, count, _, frame, _ = head.unpack_from(params, at)
            if magic != b"NRP1":
                raise ValueError("params.bin is broken")
            call: dict = {"index": index_, "count": count}
            for i, name in enumerate(names):
                has, whole, real = struct.unpack_from("<IIf", params, at + 32 + 12 * i)
                if has:
                    call[name] = {"u": whole if has & 1 else None, "f": real if has & 2 else None}
            for i, name in enumerate(matrices):
                has, *m = struct.unpack_from("<I16f", params, at + 32 + 12 * len(names) + 68 * i)
                if has:
                    call[name] = m
            self.calls.setdefault(frame, []).append(call)

    def words(self, n: int) -> np.ndarray:
        _, _, _, offset, size, *_ = self.frames[n]
        self.data.seek(offset)
        data = self.data.read(size)
        if self.version >= 2:
            magic, blocks, raw, block, _ = struct.unpack_from("<4sIQIi", data)
            if magic != b"NRZ1":
                raise ValueError(f"frame {n} is broken")
            sizes = struct.unpack_from(f"<{blocks}I", data, 24)
            at, parts = 24 + 4 * blocks, []
            for i, s in enumerate(sizes):
                part = data[at:at + (s & 0x7FFFFFFF)]
                at += s & 0x7FFFFFFF
                parts.append(part if s >> 31 else unzstd(part, block))
            data = b"".join(parts)
            if len(data) != raw:
                raise ValueError(f"frame {n} is {len(data)} bytes, not {raw}")
        return np.frombuffer(data[:len(data) // 4 * 4], np.uint32)

    def decode(self, n: int, roles=None) -> dict[str, np.ndarray]:
        """Each texture's codes. roles: only these, and what they're coded against."""
        words, out = self.words(n), {}
        for t in self.textures.values():
            wanted = roles is None or t.role in roles or any(self.textures[r].reference == t.role for r in roles if r in self.textures)
            if wanted:
                out[t.role] = codes(words, t, self.coding, out[t.reference] if t.reference else None)
        return out

    def parameters(self, n: int) -> dict:
        calls = self.calls.get(self.frames[n][2], [])
        return calls[0] if calls else {}


def real(call: dict, name: str, otherwise: float) -> float:
    v = call.get(name)
    return otherwise if v is None or v["f"] is None or not math.isfinite(v["f"]) else v["f"]


def whole(call: dict, name: str, otherwise: int = 0) -> int:
    v = call.get(name)
    return otherwise if v is None else v["u"] if v["u"] is not None else int(v["f"])


def floats(r: Recording, role: str, code: np.ndarray) -> np.ndarray:
    return np.stack([numbers(code[..., c], *r.textures[role].kinds[c]) for c in range(code.shape[2])], axis=-1)


def picture(r: Recording, role: str, code: np.ndarray, eight: bool) -> np.ndarray:
    """As R8G8B8A8 or R10G10B10A2, 32 bits for a pixel."""
    t = r.textures[role]
    if t.kinds[0][0] == UNORM:
        color = [code[..., c].astype(np.uint32) for c in range(3)]
        bits = t.kinds[0][1]
        most = 255 if eight else 1023
        if bits != (8 if eight else 10):
            color = [np.rint(c * (most / ((1 << bits) - 1))).astype(np.uint32) for c in color]
    else:  # scRGB, 1 is 80 nits: as HDR10
        light = np.maximum(floats(r, role, code[..., :3]), 0.0) * 80.0 / 10000.0
        light = np.where(np.isfinite(light), light, 0.0) @ np.array([[0.6274, 0.0691, 0.0164], [0.3293, 0.9195, 0.0880], [0.0433, 0.0114, 0.8956]], np.float32)
        p = np.minimum(light, 1.0) ** 0.1593017578125
        pq = ((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)) ** 78.84375
        color = [np.rint(pq[..., c] * 1023.0).astype(np.uint32) for c in range(3)]
    if eight:
        return color[0] | color[1] << 8 | color[2] << 16 | np.uint32(255 << 24)
    return color[0] | color[1] << 10 | color[2] << 20 | np.uint32(3 << 30)


def over_two(later: np.ndarray, earlier: np.ndarray, depth: np.ndarray, before: np.ndarray) -> np.ndarray:
    """The motion over two of the game's frames, in the texture's pixels: from a place to where it was in the frame between, and what is there from
    there on. Of the places around that one the one whose depth is nearest is taken, or an edge would get what is beside it."""
    h, w = later.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    tx, ty = x + later[..., 0], y + later[..., 1]
    inside = (tx >= -0.5) & (tx <= w - 0.5) & (ty >= -0.5) & (ty <= h - 0.5)
    cx, cy = np.rint(np.nan_to_num(tx)).astype(int), np.rint(np.nan_to_num(ty)).astype(int)
    best, found = np.full((h, w), np.inf, np.float32), later.copy()
    scale = lambda v, n: np.minimum(v.shape[n] * np.arange(w if n else h) // (w if n else h), v.shape[n] - 1)
    here, there = depth[np.ix_(scale(depth, 0), scale(depth, 1))], before[np.ix_(scale(before, 0), scale(before, 1))]
    for oy in (0, -1, 1):
        for ox in (0, -1, 1):
            px, py = np.clip(cx + ox, 0, w - 1), np.clip(cy + oy, 0, h - 1)
            off = np.abs(there[py, px] - here) + (0.0 if ox == oy == 0 else 1e-6)
            better = off < best
            best = np.where(better, off, best)
            found = np.where(better[..., None], earlier[py, px], found)
    return later + np.where(inside[..., None], found, later)  # off the screen: it goes on as it went


def export(r: Recording, to: Path, first: int, count: int, crop: tuple[int, int] | None, every: int) -> None:
    if r.feature != "fg":
        raise ValueError(f"this is a recording of {r.feature}, and frames are only generated from one of fg")
    shown, motion_, depth_ = (r.textures[n] for n in ("backbuffer", "motion", "depth"))
    chosen = list(range(first, min(first + count * every, len(r.frames))))
    if len(chosen) < 2 * every:
        raise ValueError(f"the recording has {len(r.frames)} frames")
    to.mkdir(parents=True, exist_ok=True)
    eight = shown.kinds[0] == (UNORM, 8)
    W, H = shown.width, shown.height
    cw, ch = crop or (W, H)
    cw, ch = min(cw, W) // 16 * 16, min(ch, H) // 16 * 16
    cx, cy = (W - cw) // 32 * 16, (H - ch) // 32 * 16

    def part(a: np.ndarray, width: int, height: int) -> np.ndarray:
        # The same part of a texture of another size
        x0, y0 = cx * width // W, cy * height // H
        return a[y0:y0 + max(ch * height // H, 1), x0:x0 + max(cw * width // W, 1)]

    hudless = "hudless" in r.textures and r.textures["hudless"].width == W and r.textures["hudless"].height == H
    lines, kept, held, last = [], 0, None, 0
    roles = {"backbuffer", "motion", "depth"} | ({"hudless"} if hudless else set())
    for n in chosen:
        call, c = r.parameters(n), r.decode(n, roles)
        gap = r.frames[n][6] != 0
        scale = np.array([real(call, "DLSSG.MvecScaleX", 1.0), real(call, "DLSSG.MvecScaleY", 1.0)], np.float32)
        motion = np.nan_to_num(floats(r, "motion", c["motion"])[..., :2] * scale, posinf=0.0, neginf=0.0)  # in the texture's pixels
        depth = floats(r, "depth", c["depth"])[..., 0]
        is_shown = (n - first) % every == 0
        reset = whole(call, "DLSSG.Reset") != 0 or gap or n == first
        if is_shown:
            if held is not None and not reset:
                earlier, before, reset = held["motion"], held["depth"], held["reset"]
                motion = over_two(motion, earlier, depth, before)
            picture(r, "backbuffer", part(c["backbuffer"], W, H), eight).tofile(to / f"{kept}.picture")
            if hudless:
                picture(r, "hudless", part(c["hudless"], W, H), eight).tofile(to / f"{kept}.hudless")
            part(motion, motion_.width, motion_.height).astype(np.float16).tofile(to / f"{kept}.motion")
            part(depth, depth_.width, depth_.height).astype(np.float32).tofile(to / f"{kept}.depth")
            cam = [real(call, f"DLSSG.Camera{a}{x}", 0.0) for a in ("Pos", "Up", "Right", "Fwd") for x in "XYZ"]
            fov = real(call, "DLSSG.CameraFOV", 0.0)
            if ch != H and 0.0 < fov < math.pi:  # from the top to the bottom, of the part
                fov = 2.0 * math.atan(math.tan(fov / 2.0) * ch / H)
            lines.append(f"frame {int(reset)} {whole(call, 'DLSSG.DepthInverted')} {whole(call, 'DLSSG.ColorBuffersHDR')} {real(call, 'DLSSG.CameraNear', 0.1)!r} "
                         f"{real(call, 'DLSSG.CameraFar', 1000.0)!r} {fov!r} " + " ".join(repr(v) for v in cam))
            # Where between its neighbours the one between them was, by when the game made each. A generated frame is always in the middle
            now, share = r.frames[n][5], 0.5
            if held is not None and now > last:
                share = (held["at"] - last) / (now - last)
            lines[-1] += f" {share:.4f}"
            last = now
            kept += 1
            held = None
        else:  # what is to be between the last one and the next
            picture(r, "backbuffer", part(c["backbuffer"], W, H), eight).tofile(to / f"{kept}.truth")
            held = {"motion": motion, "depth": depth, "reset": reset, "at": r.frames[n][5]}
        print(f"\r{n - first + 1} of {len(chosen)}", end="", file=sys.stderr)
    mw, mh = max(cw * motion_.width // W, 1), max(ch * motion_.height // H, 1)
    dw, dh = max(cw * depth_.width // W, 1), max(ch * depth_.height // H, 1)
    (to / "recording.txt").write_text(f"size {cw} {ch}\nbits {8 if eight else 10}\nmotion {mw} {mh}\ndepth {dw} {dh}\nhudless {int(hudless)}\n"
                                      f"between {every - 1}\nframes {kept}\n" + "\n".join(lines) + "\n", encoding="ascii")
    print(f"\n{kept} frames of {cw} x {ch}" + (", with the ones between them" if every > 1 else ""), file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_subparsers(dest="what", required=True)
    info = what.add_parser("info")
    info.add_argument("recording", type=Path)
    out = what.add_parser("export")
    out.add_argument("recording", type=Path)
    out.add_argument("folder", type=Path)
    out.add_argument("--from", dest="first", type=int, default=0)
    out.add_argument("--count", type=int, default=24)
    out.add_argument("--crop", type=lambda v: tuple(int(n) for n in v.split("x")), default=None)
    out.add_argument("--every", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    try:
        r = Recording(args.recording)
        if args.what == "info":
            print(json.dumps({"feature": r.feature, "source": r.about.get("source"), "game": r.about.get("game"), "frames": len(r.frames),
                              "gaps": sum(f[6] != 0 for f in r.frames), "textures": {t.role: f"{t.width}x{t.height} {t.format}" for t in r.textures.values()}}, indent=1))
        else:
            export(r, args.folder, args.first, args.count, args.crop, args.every)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
