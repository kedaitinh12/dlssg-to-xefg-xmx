#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Reads what a game gave frame generation, as this mod's menu records it ("Record 8 frames", src/recording/Recording.h) or the tool whose layout of the files
that is, and writes it out for tests/end_to_end/recording.cpp, which has this mod generate frames of it. Written by the layout's description.

    python tools/ReadRecording.py info RECORDING
    python tools/ReadRecording.py export RECORDING FOLDER [--from 0] [--count 24] [--crop 1280x720] [--every 2]
    python tools/ReadRecording.py check RECORDING
    python tools/ReadRecording.py export RECORDING_OF_RAY_RECONSTRUCTION FILE [--from 0] [--count 24]

With --every 2 only every second of the game's frames is given, and the ones between are what the generated frames should have been. The motion
vectors of the two steps are put together for that. check says whether the motion vectors, the depth and the picture without the interface fit the
pictures, and which of the usual mistakes it is if not: ghosts and tears come from the game's side then, not from this mod's. Of ray reconstruction it says
whether there are pixels that are no number, how the camera is moved within a pixel, and whether the reflections have a distance. What a game gave ray
reconstruction becomes one file, which own_rr.exe -play (tests/own_rr) makes the pictures of. Needs numpy, and zstandard, Python 3.14 or the zstd program where the recording is compressed.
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
        self.dxgi, self.flags = entry.get("dxgi_format", 0), entry.get("flags", 0)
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


def export_rr(r: Recording, to: Path, first: int, count: int) -> None:
    """What the mod's own ray reconstruction reads, as src/rr/OwnRr.cpp takes it from the game, in one file for own_rr.exe -play."""
    chosen = range(first, min(first + count, len(r.frames)))
    if not chosen:
        raise ValueError(f"the recording has {len(r.frames)} frames")
    missing = [n for n in ("color", "depth", "motion", "normals", "diffuse_albedo", "specular_albedo") if n not in r.textures]
    if missing:
        raise ValueError("the game didn't give " + ", ".join(missing))
    corners = {"color": "Color", "depth": "Depth", "motion": "MV", "normals": "Normals", "roughness": "Roughness", "diffuse_albedo": "DiffuseAlbedo", "specular_albedo": "SpecularAlbedo"}
    roles, out, sizes = [n for n in corners if n in r.textures], [], set()
    for n in chosen:
        call, c = r.parameters(n), r.decode(n, set(roles))
        w = whole(call, "DLSS.Render.Subrect.Dimensions.Width") or whole(call, "Width")
        h = whole(call, "DLSS.Render.Subrect.Dimensions.Height") or whole(call, "Height")
        W, H, flags = whole(call, "OutWidth"), whole(call, "OutHeight"), whole(call, "DLSS.Feature.Create.Flags")
        small = flags & 2 or r.textures["motion"].width < W or r.textures["motion"].height < H
        mw, mh = (w, h) if small else (W, H)

        def part(role: str, channels: int) -> bytes:
            x, y = (whole(call, f"DLSS.Input.{corners[role]}.Subrect.Base.{v}") for v in "XY")
            width, height = (mw, mh) if role == "motion" else (w, h)
            a = floats(r, role, c[role])[y:y + height, x:x + width, :channels]
            if a.shape[:2] != (height, width):
                raise ValueError(f"the game's {role} is smaller than it says")
            return np.concatenate([a, np.ones((height, width, channels - a.shape[2]), np.float32)], -1).astype("<f4").tobytes()

        d = r.textures["depth"]
        hardware = whole(call, "DLSS.Use.HW.Depth", -1)
        if d.flags & 2 or d.dxgi in (19, 20, 21, 40, 44, 45, 46, 55) or hardware < 0 and not d.flags & 5:  # as RrHost.h's HasHardwareDepth
            hardware = 1
        packed = whole(call, "DLSS.Roughness.Mode", -1)
        packed = "roughness" not in roles if packed < 0 else packed == 1
        camera = [call.get(name) for name in ("WorldToViewMatrix", "ViewToClipMatrix")]
        bits = bool(flags & 8) | (hardware == 1) << 1 | bool(packed) << 2 | (r.textures["normals"].kinds[0][0] == UNORM) << 3 | all(camera) << 4 | bool(flags & 4) << 5
        exposure = real(call, "DLSS.Pre.Exposure", 1.0)
        scale = [(real(call, f"MV.Scale.{v}", 1.0) or 1.0) * a / b for v, a, b in (("X", w, mw), ("Y", h, mh))]
        out.append(struct.pack("<2I5f", int(n == first or r.frames[n][6] != 0 or whole(call, "Reset") != 0), bits, real(call, "Jitter.Offset.X", 0.0), real(call, "Jitter.Offset.Y", 0.0),
                               *scale, exposure if exposure > 0.0 else 1.0)
                   + b"".join(struct.pack("<16f", *(m or [0.0] * 16)) for m in camera) + part("color", 4) + part("depth", 1) + part("motion", 2) + part("normals", 4)
                   + (part("roughness", 1) if "roughness" in roles and not packed else np.ones(w * h, "<f4").tobytes()) + part("diffuse_albedo", 4) + part("specular_albedo", 4))
        sizes.add((w, h, mw, mh, W, H))
        if len(sizes) > 1:
            raise ValueError("the picture's size changes in it: take the frames before or after that (--from, --count)")
        print(f"\r{n - first + 1} of {len(chosen)}", end="", file=sys.stderr)
    to.parent.mkdir(parents=True, exist_ok=True)
    with open(to, "wb") as f:
        f.write(struct.pack("<4s7I", b"RRP1", *sizes.pop(), len(out)))
        f.writelines(out)
    print(f"\n{len(out)} frames of {w} x {h}, to {W} x {H}", file=sys.stderr)


# ---- Whether what the game gave is right. How the vectors and the depth are judged is after nr_input_check.hpp of DLSSNR-RDNA3 (MIT, Copyright (c) 2026
# mochizuki0323): the frame before, moved by the vectors, has to be nearer to the frame than when it is moved in any of the ways that are usually wrong

def used(call: dict, name: str, a: np.ndarray) -> np.ndarray:
    """The part of a texture that the game says is used."""
    x, y, w, h = (whole(call, f"DLSSG.{name}Subrect{v}") for v in ("BaseX", "BaseY", "Width", "Height"))
    return a[y:y + h, x:x + w] if w > 0 and h > 0 and x + w <= a.shape[1] and y + h <= a.shape[0] else a


def luma(r: Recording, role: str, code: np.ndarray) -> np.ndarray:
    p = picture(r, role, code, False)
    return ((p & 1023) * 0.2126 + (p >> 10 & 1023) * 0.7152 + (p >> 20 & 1023) * 0.0722).astype(np.float32) / 1023.0


def sampled(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Between the pixels, whose middles are at whole numbers."""
    x, y = np.clip(x, 0.0, a.shape[1] - 1.001), np.clip(y, 0.0, a.shape[0] - 1.001)
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    fx, fy = x - ix, y - iy
    return (a[iy, ix] * (1 - fx) + a[iy, ix + 1] * fx) * (1 - fy) + (a[iy + 1, ix] * (1 - fx) + a[iy + 1, ix + 1] * fx) * fy


def spread(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """At so many pixels, each from the one at its place."""
    return a if a.shape[:2] == (h, w) else a[np.arange(h) * a.shape[0] // h][:, np.arange(w) * a.shape[1] // w]


def slope(a: np.ndarray) -> np.ndarray:
    g = np.zeros_like(a, np.float32)
    g[:, 1:-1] += np.abs(a[:, 2:] - a[:, :-2])
    g[1:-1] += np.abs(a[2:] - a[:-2])
    return g


def judge_motion(frames: list[dict]) -> tuple[str, str]:
    """frames: of each the brightness, the vectors in the picture's pixels, None where they can't be used, and whether it goes on from the one before."""
    rng, cur, past, places, moves, before, after = np.random.default_rng(1), [], [], [], [], [], []
    h, w = frames[0]["luma"].shape
    for n in range(1, len(frames)):
        f, m = frames[n], frames[n]["motion"]
        if m is None or not f["follows"]:
            continue
        # Where nothing is to be seen in the picture every vector fits
        ok = (slope(f["luma"]) > 0.02) & np.isfinite(m).all(-1) & (np.hypot(m[..., 0], m[..., 1]) > 0.5)
        ok[:4], ok[-4:], ok[:, :4], ok[:, -4:] = False, False, False, False
        y, x = np.nonzero(ok)
        if len(y) < 200:
            continue
        some = rng.choice(len(y), min(len(y), 20000), replace=False)
        y, x = y[some], x[some]
        cur.append(f["luma"][y, x])
        past.append(np.full(len(y), n - 1))
        places.append(np.stack([x, y], -1).astype(np.float32))
        moves.append(m[y, x])
        for to, other in ((before, n - 1), (after, n + 1)):
            o = frames[other]["motion"] if 0 < other < len(frames) else None
            there = m[y, x] if o is None else o[y, x]
            to.append(np.where(np.isfinite(there).all(-1, keepdims=True), there, m[y, x]))  # that frame can have some that are no number
    if not cur:
        return "unknown", "nothing moves in it, or the picture begins anew at every frame. Record while the camera turns"
    cur, past, places, moves = (np.concatenate(a) for a in (cur, past, places, moves))
    far = np.percentile(np.abs(moves), 95, axis=0)
    if far.max() < 2.0:
        return "unknown", f"it moves by less than two pixels ({far.max():.1f}), as much as the picture trembles anyway. Record while the camera turns faster"
    # Only places that stay within the picture whichever way it is
    reach = places + moves * 3.0, places - moves * 1.5
    inside = np.all([(p[:, 0] > 1) & (p[:, 0] < w - 2) & (p[:, 1] > 1) & (p[:, 1] < h - 2) for p in reach], axis=0)
    if inside.sum() < 200:
        inside[:] = True

    def error(by: np.ndarray) -> float:
        to = places + by
        total = 0.0
        for n in np.unique(past):
            here = inside & (past == n)
            total += float(np.abs(cur[here] - sampled(frames[n]["luma"], to[here, 0], to[here, 1])).sum())
        return total / int(inside.sum())

    still, given = error(moves * 0.0), error(moves)
    across, down = far[0] >= 2.0, far[1] >= 2.0
    best, kx, ky = given, 1.0, 1.0
    for step, reach_ in ((0.25, None), (0.05, 5)):
        ax = [kx + i * step for i in range(-reach_, reach_ + 1)] if reach_ else [i * step for i in range(-6, 13)]
        ay = [ky + i * step for i in range(-reach_, reach_ + 1)] if reach_ else [i * step for i in range(-6, 13)]
        for y in ay if down else [1.0]:
            for x in ax if across else [1.0]:
                e = error(moves * np.array([x, y], np.float32))
                if e < best * 0.999:
                    best, kx, ky = e, x, y
    near = lambda k, to, known: not known or abs(k - to) <= 0.2 * abs(to) + 0.05
    is_ = lambda x, y: near(kx, x, across) and near(ky, y, down)
    numbers_ = f"off by {given:.4f}, {still:.4f} without any motion, {best:.4f} at best, which is {kx:.2f} across and {ky:.2f} down times what the game says"
    only = "" if across and down else ", and nothing is known of the other direction: it only moves " + ("across" if across else "up and down")
    for name, other, by in (("early", "before", np.concatenate(before)), ("late", "after", np.concatenate(after))):
        if (e := error(by)) < 0.6 * min(given, best / 0.9):
            return "wrong", f"they are a frame {name}: with those of the frame {other} it is off by {e:.4f} ({numbers_})"
    if is_(1.0, 1.0):
        if given < 0.8 * still:
            return "right", numbers_ + only
        return "doubtful", f"they are hardly better than none, as if they were of something else ({numbers_})"
    if best > 0.8 * still:
        return "doubtful", f"no length and no direction of them fits ({numbers_})"
    for x, y, name in ((2.0, 2.0, "they are half as long as they should be"), (0.5, 0.5, "they are twice as long as they should be"), (-1.0, -1.0, "they point the other way"),
                       (-1.0, 1.0, "they point the other way across"), (1.0, -1.0, "they point the other way up and down")):
        if is_(x, y):
            return "wrong", f"{name} ({numbers_}){only}"
    return "wrong", f"they have another scale than the game says ({numbers_}){only}"


def judge_depth(depth: np.ndarray, inverted: bool) -> tuple[str, str]:
    """Which end is far. The sky is at the end of the range, and where none is to be seen the top of a picture mostly is farther than the bottom."""
    d = depth[np.isfinite(depth)]
    if not len(d) or float(d.max()) == float(d.min()):
        return "wrong", "it is the same everywhere, so nothing was drawn to it"
    zero, one, quarter = float((d <= 0.0).mean()), float((d >= 1.0).mean()), max(depth.shape[0] // 4, 1)
    top, bottom = float(np.nanmean(depth[:quarter])), float(np.nanmean(depth[-quarter:]))
    said = "0 is far" if inverted else "1 is far"
    if zero > 0.005 and zero > 4 * one:
        far, why = True, f"{100 * zero:.0f} % of it is 0, as a sky"
    elif one > 0.005 and one > 4 * zero:
        far, why = False, f"{100 * one:.0f} % of it is 1, as a sky"
    elif abs(top - bottom) > 0.05 * float(np.percentile(d, 99) - np.percentile(d, 1)):
        far = top < bottom
        why = f"no sky is to be seen. The top has {top:.4g} and the bottom {bottom:.4g}"
        if far != inverted:
            return "doubtful", f"the game says {said}, and {why}. In a room that can be right"
    else:
        return "unknown", f"the game says {said}. Neither a sky nor the ground is to be seen"
    return ("right" if far == inverted else "wrong"), f"the game says {said}, and {why}"


def judge_place(depth: np.ndarray, light: np.ndarray) -> tuple[str, str]:
    """Whether the edges in the depth are where those of the picture are, in each quarter of it."""
    h, w = depth.shape
    H, W = light.shape
    by, bx = max(H // h, 1), max(W // w, 1)  # the picture at the depth's size
    small = light[:H // by * by, :W // bx * bx].reshape(H // by, by, W // bx, bx).mean((1, 3))
    small = spread(small, h, w)
    d = np.where(np.isfinite(depth), depth, 0.0).astype(np.float64)
    edges = slope(np.log(np.maximum(d, 1e-7)).astype(np.float32)) + slope(np.log(np.maximum(1.0 - np.minimum(d, 1.0), 1e-7)).astype(np.float32))
    edges, other = np.minimum(edges, np.percentile(edges, 99) + 1e-9), slope(small)
    other = np.minimum(other, np.percentile(other, 99) + 1e-9)
    most, found = 8, []
    for qy in (0, 1):
        for qx in (0, 1):
            y0, x0, qh, qw = qy * (h // 2) + most, qx * (w // 2) + most, h // 2 - 2 * most, w // 2 - 2 * most
            if qh < 32 or qw < 32:
                return "unknown", "it is too small"
            a = edges[y0:y0 + qh, x0:x0 + qw]
            a = a - a.mean()
            scores = {}
            for sy in range(-most, most + 1):
                for sx in range(-most, most + 1):
                    b = other[y0 + sy:y0 + sy + qh, x0 + sx:x0 + sx + qw]
                    b = b - b.mean()
                    scores[sx, sy] = float((a * b).sum() / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12))
            best = max(scores, key=scores.get)
            if scores[best] > 0.15:
                found.append((best, scores[best], max(scores[x, y] for x in (-1, 0, 1) for y in (-1, 0, 1))))
    if len(found) < 2:
        return "unknown", "its edges and the picture's have too little in common to tell"
    off = [f for f in found if max(abs(f[0][0]), abs(f[0][1])) > 1 and f[1] > 1.15 * f[2]]
    text = ", ".join(f"{f[0][0]:+d} {f[0][1]:+d}" for f in found)
    if len(off) >= 2:
        return "wrong", f"its edges are beside the picture's, by {text} of its pixels in the quarters where that can be seen: another size, another part of the texture, or an old one"
    return "right", f"its edges are where the picture's are ({text} pixels off in the quarters)"


def judge_bare(frames: list[dict]) -> tuple[str, str]:
    """The picture without the interface: of the same frame as the shown one, or of another."""
    same, before, after = [], [], []
    differ = lambda a, b: float((np.abs(a - b) > 0.02).mean())
    for n, f in enumerate(frames):
        same.append(differ(f["bare"], f["shown"]))
        if n and f["follows"]:
            before.append((same[-1], differ(f["bare"], frames[n - 1]["shown"])))
        if n + 1 < len(frames) and frames[n + 1]["follows"]:
            after.append((same[-1], differ(f["bare"], frames[n + 1]["shown"])))
    here = float(np.mean(same))
    for name, pairs in (("before", before), ("after", after)):
        if pairs and np.mean([b for _, b in pairs]) < 0.6 * np.mean([a for a, _ in pairs]):
            return "wrong", f"it is that of the frame {name}: {100 * np.mean([b for _, b in pairs]):.1f} % of the pixels differ from that one, and {100 * np.mean([a for a, _ in pairs]):.1f} % from its own"
    if here > 0.6:
        return "doubtful", f"{100 * here:.0f} % of the pixels differ from the shown picture, so something changes the colors after it, as RenoDX or ReShade do, or it is another picture"
    if here == 0.0:
        return "right", "it is the same as the shown one: there was no interface, or it is in both"
    return "right", f"{100 * here:.1f} % of the pixels differ from the shown picture, which are the interface"


# Numbers that are none, and how often the camera is moved to another place within a pixel, are what Tequila looks after for the same upscalers
# (crates/larp-gpu/src/dlss.rs and dlss/sanitize.rs, GPL-3.0-or-later)

def judge_numbers(broken: dict[str, list[int]]) -> tuple[str, str]:
    """broken: of each texture how many pixels are no number, picture by picture."""
    bad = {name: n for name, n in broken.items() if any(n)}
    if not bad:
        return "right", "every pixel of " + ", ".join(broken) + " is a number"
    return "wrong", ", ".join(f"{name}: up to {max(n)} pixels in {sum(v != 0 for v in n)} of {len(n)} pictures" for name, n in bad.items()) + " are NaN or infinite, which an upscaler makes black squares of"


def no_numbers(r: Recording, role: str, code: np.ndarray, part=lambda a: a) -> int | None:
    """None: this texture can't have any."""
    if r.textures[role].kinds[0][0] == UNORM:
        return None
    return int((~np.isfinite(part(floats(r, role, code)))).any(-1).sum())


def judge_jitter(places: list[tuple[float, float]]) -> tuple[str, str]:
    if any(not math.isfinite(v) or abs(v) > 1.0 for p in places for v in p):
        return "wrong", "it is more than a pixel, so it isn't given in pixels"
    if len(set(places)) == 1:
        return "wrong", "the camera isn't moved within a pixel from picture to picture, so nothing can be learned from the ones before"
    n = len(places)
    again = next((p for p in range(1, n) if all(places[i] == places[i + p] for i in range(n - p)) and n - p >= 2), 0)
    if again:
        return ("doubtful" if again < 32 else "right"), f"the camera goes through {again} places within a pixel and starts again. Ray reconstruction does better with 32 or more"
    return ("right" if n > 32 else "unknown"), f"{len(set(places))} places in {n} pictures" + ("" if n > 32 else ", which are too few to see when it starts again")


def judge_reflections(given: dict[str, list[float]]) -> tuple[str, str]:
    """given: how much of the picture has a distance, by texture."""
    if not given:
        return "doubtful", "the game doesn't say how far away what is mirrored is. It is moved like the surface then, and smears when the camera moves"
    name, parts = max(given.items(), key=lambda g: max(g[1]))
    if max(parts) == 0.0:
        return "wrong", f"{name} has no distance anywhere"
    return "right", f"{name} has one in {100 * float(np.mean(parts)):.0f} % of the picture"


def check_rr(r: Recording) -> dict[str, tuple[str, str]]:
    corners = {"color": "Color", "depth": "Depth", "motion": "MV", "normals": "Normals", "diffuse_albedo": "DiffuseAlbedo", "specular_albedo": "SpecularAlbedo"}
    distances = {"specular_hit_distance": "DLSSD.SpecularHitDistance", "specular_ray": "DLSSD.SpecularRayDirectionHitDistance"}
    roles = [n for n in (*corners, *distances) if n in r.textures]
    broken, given, places = {}, {}, []
    for n in range(len(r.frames)):
        call, c = r.parameters(n), r.decode(n, set(roles))
        w = whole(call, "DLSS.Render.Subrect.Dimensions.Width") or whole(call, "Width")
        h = whole(call, "DLSS.Render.Subrect.Dimensions.Height") or whole(call, "Height")
        for role in roles:
            base = f"DLSS.Input.{corners[role]}" if role in corners else distances[role]
            x, y = (whole(call, f"{base}.Subrect.Base.{v}") for v in "XY")
            # Vectors at the output's size are looked at as a whole
            part = (lambda a: a) if role == "motion" and not whole(call, "DLSS.Feature.Create.Flags") & 2 else lambda a, x=x, y=y: a[y:y + h, x:x + w]
            if (bad := no_numbers(r, role, c[role], part)) is not None:
                broken.setdefault(role, []).append(bad)
            if role in distances:
                a = part(floats(r, role, c[role]))[..., -1]
                given.setdefault(role, []).append(float((np.isfinite(a) & (a > 0.0)).mean()))
        places.append((real(call, "Jitter.Offset.X", 0.0), real(call, "Jitter.Offset.Y", 0.0)))
        print(f"\r{n + 1} of {len(r.frames)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    out = {"numbers": judge_numbers(broken)} if broken else {}
    return out | {"jitter": judge_jitter(places), "how far away what is mirrored is": judge_reflections(given)}


def check(r: Recording) -> dict[str, tuple[str, str]]:
    """What is right and wrong, by name: right, wrong, doubtful or unknown, and why."""
    if r.feature == "rr":
        return check_rr(r)
    if r.feature != "fg":
        raise ValueError(f"this is a recording of {r.feature}")
    broken = {}
    shown = r.textures["backbuffer"]
    bare = "hudless" in r.textures and (r.textures["hudless"].width, r.textures["hudless"].height) == (shown.width, shown.height)
    frames, out = [], {}
    for n in range(len(r.frames)):
        call, c = r.parameters(n), r.decode(n, {"backbuffer", "motion", "depth"} | ({"hudless"} if bare else set()))
        light = used(call, "Backbuffer", luma(r, "backbuffer", c["backbuffer"]))
        for role, name in (("backbuffer", "Backbuffer"), ("hudless", "HUDLess"), ("motion", "MVecs"), ("depth", "Depth")):
            if role in c and (bad := no_numbers(r, role, c[role], lambda a, name=name: used(call, name, a))) is not None:
                broken.setdefault(role, []).append(bad)
        f = {"shown": light, "luma": light, "follows": n > 0 and r.frames[n][6] == 0 and whole(call, "DLSSG.Reset") == 0,
             "depth": used(call, "Depth", floats(r, "depth", c["depth"])[..., 0]), "inverted": whole(call, "DLSSG.DepthInverted") != 0, "motion": None}
        if bare and (b := used(call, "HUDLess", luma(r, "hudless", c["hudless"]))).shape == light.shape:
            f["bare"] = f["luma"] = b  # an interface doesn't go with the vectors
        raw = used(call, "MVecs", floats(r, "motion", c["motion"])[..., :2]).astype(np.float32)
        mh, mw = raw.shape[:2]
        m = raw * np.array([real(call, "DLSSG.MvecScaleX", 1.0) * light.shape[1] / mw, real(call, "DLSSG.MvecScaleY", 1.0) * light.shape[0] / mh], np.float32)
        nothing = call.get("DLSSG.MvecInvalidValue")
        if nothing is not None and nothing["f"]:
            m[(raw == np.float32(nothing["f"])).any(-1)] = np.nan
        if whole(call, "DLSSG.CameraMotionIncluded", 1) != 0:
            f["motion"] = spread(m, *light.shape)
        frames.append(f)
        print(f"\r{n + 1} of {len(r.frames)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    if len(frames) < 2:
        raise ValueError("there is only one frame")
    if all(f["motion"] is None for f in frames):
        out["motion vectors"] = "unknown", "the game says that the camera's motion isn't in them, so they can't be compared with the pictures"
    else:
        out["motion vectors"] = judge_motion(frames)
    middle = frames[len(frames) // 2]
    out["depth"] = judge_depth(middle["depth"], middle["inverted"])
    out["depth's place"] = judge_place(middle["depth"], middle["luma"])
    if all("bare" in f for f in frames):
        out["picture without the interface"] = judge_bare(frames)
    if any(any(n) for n in broken.values()):
        out["numbers"] = judge_numbers(broken)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_subparsers(dest="what", required=True)
    info = what.add_parser("info")
    info.add_argument("recording", type=Path)
    judge = what.add_parser("check")
    judge.add_argument("recording", type=Path)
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
        elif args.what == "check":
            for name, (verdict, why) in check(r).items():
                print(f"{verdict.upper():8} {name}: {why}")
        elif r.feature == "rr":
            export_rr(r, args.folder, args.first, args.count)
        else:
            export(r, args.folder, args.first, args.count, args.crop, args.every)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
