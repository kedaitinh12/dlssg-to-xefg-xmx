#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""tools/ReadRecording.py against a recording that is made here by the same description: every code comes back, and what is
written out for recording.cpp is what the frames had. With a folder, what was written out of a made-up game stays there, for recording.exe. With that
folder and the file that recording.exe -record wrote: what the mod itself recorded of these frames has every bit of them. With -rr and the folder that
ray_reconstruction.exe wrote: the same for what a game gives ray reconstruction."""
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ReadRecording as rr

NAMES = ["DLSSG.Reset", "DLSSG.DepthInverted", "DLSSG.MvecScaleX", "DLSSG.MvecScaleY", "DLSSG.CameraNear", "DLSSG.CameraFar", "DLSSG.CameraFOV"]


def bits_of(values: np.ndarray) -> int:
    return int(values.max()).bit_length()


def pack(values, width: int) -> list[int]:
    """Numbers of so many bits, one after the other from the lowest bit on, in whole words."""
    whole = 0
    for i, v in enumerate(values):
        whole |= int(v) << (i * width)
    return [(whole >> (32 * w)) & 0xFFFFFFFF for w in range((len(values) * width + 31) // 32)]


def as_words(data: list[int]) -> list[int]:
    data = data + [0] * (-len(data) % 4)
    return list(struct.unpack(f"<{len(data) // 4}I", bytes(data)))


def encode(code: np.ndarray, widths: list[int], reference: np.ndarray | None) -> list[list[int]]:
    """A texture's chunks. The fewest bits for each tile and channel, some of them kept apart where that is less."""
    h, w, channels = code.shape
    down, across = (h + 7) // 8, (w + 7) // 8
    full = np.zeros((down * 8, across * 8, channels), np.int64)
    if reference is not None:
        full[:h, :w] = code - reference[..., :channels]
    else:
        full[:h, :w] = code
        full[:h, w:] = full[:h, w - 1:w]
        full[h:] = full[h - 1:h]
        left = np.concatenate([np.zeros_like(full[:, :1]), full[:, :-1]], axis=1)
        across_ = full - left
        for y in range(0, down * 8, 8):
            tile = across_[y:y + 8].copy()
            tile[1:] -= across_[y:y + 7]
            full[y:y + 8] = tile
    for c, bits in enumerate(widths):
        r = full[..., c] & ((1 << bits) - 1)
        r = np.where(r >= 1 << (bits - 1), r - (1 << bits), r)
        full[..., c] = np.where(r < 0, -2 * r - 1, 2 * r)
    chunks = []
    for ty in range(down):
        for begin in range(0, across, 32):
            heads, body, more, above = [], [], [], []
            for tx in range(begin, min(begin + 32, across)):
                for c in range(channels):
                    z = full[ty * 8:ty * 8 + 8, tx * 8:tx * 8 + 8, c].ravel()
                    B = bits_of(z)
                    best, least = B, 64 * B
                    for b in range(B):
                        size = 64 * (b + 1) + int((z >> b != 0).sum()) * (B - b) + 8
                        if size < least:
                            best, least = b, size
                    apart = best < B
                    heads.append(best | (0x80 if apart else 0))
                    low = [int(v) & ((1 << best) - 1) | (int(v >> best != 0) << best if apart else 0) for v in z]
                    body += pack(low, best + apart)
                    if apart:
                        more.append(B - best)
                        above += [(int(v) >> best, B - best) for v in z if v >> best]
            whole, at = 0, 0
            for v, n in above:
                whole |= v << at
                at += n
            chunks.append(as_words(heads) + body + as_words(more) + [(whole >> (32 * i)) & 0xFFFFFFFF for i in range((at + 31) // 32)])
    return chunks


def ordered(values: np.ndarray, half: bool) -> np.ndarray:
    raw = values.astype(np.float16).view(np.uint16).astype(np.int64) if half else values.astype(np.float32).view(np.uint32).astype(np.int64)
    top = 0x8000 if half else 0x80000000
    return np.where(raw & top, raw ^ (2 * top - 1), raw | top)


def write(folder: Path, frames: list[dict], textures: list[dict], calls: list[list[float]], gaps: set[int] = frozenset(), names: list[str] = NAMES,
          matrices: dict[str, list[list[float]]] | None = None, feature: str = "fg") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table, at = [], 4
    for t in textures:
        t["table"] = at
        at += 2 * ((t["width"] + 255) // 256) * ((t["height"] + 7) // 8)
    data, index, params = b"", b"", b""
    for n, frame in enumerate(frames):
        slot = [0] * at
        for t in textures:
            chunks = encode(frame[t["role"]], t["widths"], frame[t["reference"]] if t["reference"] else None)
            for i, chunk in reversed(list(enumerate(chunks))):  # the graphics card puts them down in any order
                slot[t["table"] + 2 * i:t["table"] + 2 * i + 2] = [len(slot), len(chunk)]
                slot += chunk
        slot[0] = len(slot)
        raw = struct.pack(f"<{len(slot)}I", *slot)
        parts = [raw[i:i + 65536] for i in range(0, len(raw), 65536)]
        stored = []
        for i, part in enumerate(parts):
            squeezed = None
            if i % 2 == 0:
                try:
                    import zstandard
                    squeezed = zstandard.ZstdCompressor(level=1).compress(part)
                except ImportError:
                    pass
            stored.append((squeezed, len(squeezed)) if squeezed else (part, len(part) | 1 << 31))
        block = struct.pack("<4sIQIi", b"NRZ1", len(parts), len(raw), 65536, 1) + b"".join(struct.pack("<I", s) for _, s in stored) + b"".join(p for p, _ in stored)
        index += rr.Recording.INDEX.pack(b"NRI1", n, 100 + n, len(data), len(block), 0, int(n in gaps), 0.0, 0.0, len(raw), 0.0, 0)
        data += block
        for i in range(2):  # as for two generated frames
            params += struct.pack("<4sIIIQq", b"NRP1", i + 1, 2, 0, 100 + n, 0) + b"".join(struct.pack("<IIf", 3, int(abs(v)), v) for v in calls[n]) + b"".join(
                struct.pack("<I16f", 1, *m[n]) for m in (matrices or {}).values())
    (folder / "frames.bin").write_bytes(data)
    (folder / "frames.idx").write_bytes(index)
    (folder / "params.bin").write_bytes(params)
    (folder / "record.json").write_text(json.dumps({"format": "frames-record-4", "coding": 3, "feature": feature, "source": "made up", "game": "made up", "parameters": names,
                                                    "matrices": list(matrices or {}), "textures": [{k: v for k, v in t.items() if k != "widths"} for t in textures]}), encoding="utf-8")


def game(w: int, h: int, count: int, pan=(6, 2), box=(-4, 2)) -> tuple[list[dict], list[dict]]:
    """A scene that goes by with a box in front of it that goes its own way, both known at every frame, and an interface."""
    textures = [dict(role="hudless", vk_format=64, width=w, height=h, channels=4, kinds=10 | 10 << 8 | 10 << 16 | 2 << 24, widths=[10, 10, 10, 2], reference=None),
                dict(role="backbuffer", vk_format=64, width=w, height=h, channels=4, kinds=10 | 10 << 8 | 10 << 16 | 2 << 24, widths=[10, 10, 10, 2], reference="hudless"),
                dict(role="depth", vk_format=126, width=w // 2, height=h // 2, channels=1, kinds=2 << 5, widths=[32], reference=None, depth=True),
                dict(role="motion", vk_format=83, width=w // 2, height=h // 2, channels=2, kinds=(1 << 5) | (1 << 5) << 8, widths=[16, 16], reference=None)]

    def at(t: int, x: np.ndarray, y: np.ndarray):
        own = (np.abs(x - w * 0.6 - box[0] * t) < w // 10) & (np.abs(y - h * 0.4 - box[1] * t) < h // 8)
        u, v = np.where(own, x - box[0] * t, x - pan[0] * t), np.where(own, y - box[1] * t, y - pan[1] * t)
        color = np.stack([0.45 + 0.2 * np.sin(u * 0.31 + 0.9 * np.sin(v * 0.11)) + 0.1 * own, 0.45 + 0.2 * np.sin(u * 0.23 + v * 0.17), 0.45 + 0.2 * np.cos(u * 0.19 - v * 0.27) - 0.1 * own], -1)
        return own, color

    frames = []
    for t in range(count):
        y, x = np.mgrid[0:h, 0:w]
        _, color = at(t, x + 0.5, y + 0.5)
        code = np.concatenate([np.rint(color * 1023).astype(np.int64), np.full((h, w, 1), 3)], -1)
        shown = code.copy()
        shown[4:12, 8:w // 4, :3] = np.where(((x // 3) % 2 == 0)[4:12, 8:w // 4, None], 1000, 40)
        y, x = np.mgrid[0:h // 2, 0:w // 2]
        own, _ = at(t, 2 * x + 1.0, 2 * y + 1.0)
        motion = np.where(own[..., None], np.array(box), np.array(pan)) * -1.0
        frames.append({"hudless": code, "backbuffer": shown, "depth": ordered(np.where(own, 0.6, 0.2)[..., None], False), "motion": ordered(motion, True)})
    return frames, textures


def blocks(w: int, h: int, count: int) -> tuple[list[dict], list[dict]]:
    """Blocks at several distances under a sky, and a camera that turns to and fro, and up and down: each frame has other vectors than the one before."""
    rng = np.random.default_rng(11)
    place = lambda t: (9.0 * math.sin(1.1 * t) + 5.0 * t, 6.0 * math.sin(1.7 * t + 0.6))
    y, x = np.mgrid[0:h, 0:w]
    grain = rng.random((h * 2, w * 2))
    grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1) + np.roll(grain, (1, 1), (0, 1))) / 4  # so that half a pixel is half a step
    things = [(0.0, 0, 0, 0, 0, 0.55, 0.0)]  # the sky: how far, where, how large, how bright and how rough it is
    things += [(0.02, -w, h * 0.3, 4 * w, 4 * h, 0.35, 0.5)]
    things += sorted((float(rng.uniform(0.05, 0.6)), float(rng.uniform(-0.2, 1.4) * w), float(rng.uniform(0.25, 0.9) * h), float(rng.uniform(0.06, 0.16) * w),
                      float(rng.uniform(0.1, 0.3) * h), float(rng.uniform(0.1, 0.9)), 0.35) for _ in range(40))
    frames = []
    for t in range(count):
        now, then = place(t), place(t - 1)
        light, depth, motion = np.zeros((h, w)), np.zeros((h, w)), np.zeros((h, w, 2))
        for d, left, top, width, height, bright, rough in things:
            near = 0.6 + d
            ox, oy = round(now[0] * near), round(now[1] * near)
            here = np.ones((h, w), bool) if d == 0.0 else (x - ox >= left) & (x - ox < left + width) & (y - oy >= top) & (y - oy < top + height)
            u, v = (x - ox + int(d * 977)) % (2 * w), (y - oy + int(d * 613)) % (2 * h)
            light = np.where(here, bright + (rough or 0.15) * (grain[v, u] - 0.5), light)
            depth = np.where(here, d, depth)
            motion = np.where(here[..., None], np.array([round(then[0] * near) - ox, round(then[1] * near) - oy], float), motion)
        code = np.concatenate([np.repeat(np.rint(np.clip(light, 0, 1) * 1023).astype(np.int64)[..., None], 3, -1), np.full((h, w, 1), 3)], -1)
        shown = code.copy()
        shown[h - 20:h - 6, 10:w // 3, :3] = np.where(((x // 4) % 2 == 0)[h - 20:h - 6, 10:w // 3, None], 1000, 40)
        frames.append({"hudless": code, "backbuffer": shown, "depth": ordered(depth[::2, ::2, None], False), "motion": ordered(motion[::2, ::2], True)})
    return frames, game(w, h, 0)[1]


def judged(check, temp: Path) -> None:
    """tools/ReadRecording.py check: a game that gives everything right, and one for each mistake."""
    w, h, count = 320, 192, 5
    frames, textures = blocks(w, h, count)
    usual = [1.0, 0.5, 0.5, 0.1, 1000.0, 1.0]

    def say(name: str, what: str, wanted: str, words: str = "", numbers: list[float] = usual, change=lambda n, f: f, calls=None) -> None:
        folder = temp / name.replace(" ", "_")
        write(folder, [change(n, dict(f)) for n, f in enumerate(frames)], textures, calls or [[float(n == 0), *numbers] for n in range(count)])
        r = rr.Recording(folder)
        out = rr.check(r)
        r.data.close()
        verdict, why = out[what]
        print(f"     {name}, {what}: {verdict}, {why}")
        check(f"check, {name}: {wanted}", verdict == wanted and words in why)

    def with_motion(n: int, f: dict, of) -> dict:
        m = np.stack([rr.numbers(f["motion"][..., c], rr.FP16, 16) for c in range(2)], -1)
        return {**f, "motion": ordered(of(m), True)}

    for what in ("motion vectors", "depth", "depth's place", "picture without the interface"):
        say("all is right", what, "right")
    say("the other way", "motion vectors", "wrong", "point the other way (", [1.0, -0.5, -0.5, 0.1, 1000.0, 1.0])
    say("up is down", "motion vectors", "wrong", "the other way up and down", [1.0, 0.5, -0.5, 0.1, 1000.0, 1.0])
    say("too short", "motion vectors", "wrong", "half as long", [1.0, 0.25, 0.25, 0.1, 1000.0, 1.0])
    say("too long", "motion vectors", "wrong", "twice as long", [1.0, 1.0, 1.0, 0.1, 1000.0, 1.0])
    say("a frame late", "motion vectors", "wrong", "a frame late", change=lambda n, f: {**f, "motion": frames[max(n - 1, 0)]["motion"]})
    say("of nothing", "motion vectors", "doubtful", change=lambda n, f: with_motion(n, f, lambda m: np.random.default_rng(n).uniform(-16.0, 16.0, m.shape)))
    say("standing still", "motion vectors", "unknown", change=lambda n, f: with_motion(n, f, lambda m: m * 0.0))
    say("always anew", "motion vectors", "unknown", calls=[[1.0, *usual]] * count)
    say("depth the other way", "depth", "wrong", "1 is far", [0.0, *usual[1:]])
    say("depth of another size", "depth's place", "wrong", "beside", change=lambda n, f: {**f, "depth": f["depth"][np.arange(h // 2) * 85 // 100][:, np.arange(w // 2) * 85 // 100]})
    say("no depth", "depth", "wrong", "the same everywhere", change=lambda n, f: {**f, "depth": f["depth"] * 0 + int(ordered(np.zeros(1), False)[0])})
    say("the picture of the frame before", "picture without the interface", "wrong", "of the frame before", change=lambda n, f: {**f, "hudless": frames[max(n - 1, 0)]["hudless"]})
    say("other colors", "picture without the interface", "doubtful", "colors", change=lambda n, f: {**f, "hudless": f["hudless"] * 3 // 4})

    def holes(m: np.ndarray) -> np.ndarray:
        m[5, 7:10, 0], m[9, 9, 1] = np.nan, -np.inf
        return m

    say("vectors that are no number", "numbers", "wrong", "motion: up to 4 pixels in 2 of 5", change=lambda n, f: with_motion(n, f, holes) if n in (1, 3) else f)


def judged_rr(check, temp: Path) -> None:
    """The same for what a game gives ray reconstruction."""
    w, h = 96, 56
    kinds = {4: (97, 1 | 1 << 8 | 1 << 16 | 1 << 24), 2: (83, 1 | 1 << 8), 1: (76, 1)}  # halves
    textures = [dict(role=role, vk_format=126 if role == "depth" else kinds[n][0], width=w, height=h, channels=n, kinds=2 << 5 if role == "depth" else kinds[n][1] << 5,
                     widths=[32 if role == "depth" else 16] * n, reference=None) for role, n in (("color", 4), ("depth", 1), ("motion", 2), ("specular_hit_distance", 1))]
    halton = lambda i, base: 0.0 if i == 0 else (i % base) / base + halton(i // base, base) / base

    def say(name: str, what: str, wanted: str, words: str = "", count: int = 8, places: int = 64, change=lambda n, f: f, without: str = "") -> None:
        folder, frames, calls, rng = temp / ("rr_" + name.replace(" ", "_")), [], [], np.random.default_rng(3)
        for n in range(count):
            f = {t["role"]: rng.uniform(0.0, 9.0, (h, w, t["channels"])) for t in textures if t["role"] != without}
            frames.append({role: ordered(v, role != "depth") for role, v in change(n, f).items()})
            calls.append([64.0, 40.0, 3.0, halton(n % places + 1, 2) - 0.5, halton(n % places + 1, 3) - 0.5])
        write(folder, frames, [t for t in textures if t["role"] != without], calls, names=["Width", "Height", "DLSS.Feature.Create.Flags", "Jitter.Offset.X", "Jitter.Offset.Y"], feature="rr")
        r = rr.Recording(folder)
        verdict, why = rr.check(r)[what]
        r.data.close()
        print(f"     ray reconstruction, {name}, {what}: {verdict}, {why}")
        check(f"check of ray reconstruction, {name}: {wanted}", verdict == wanted and words in why)

    def with_holes(n: int, f: dict, x: int) -> dict:
        if n == 2:
            f["color"][3, x:x + 2, 1] = np.nan
        return f

    distance = "how far away what is mirrored is"
    say("all is right", "numbers", "right", "color, depth, motion")
    say("holes in the picture", "numbers", "wrong", "color: up to 2 pixels in 1 of 8", change=lambda n, f: with_holes(n, f, 20))
    say("holes beside what is used", "numbers", "right", change=lambda n, f: with_holes(n, f, 64))
    say("few pictures", "jitter", "unknown", "8 places in 8 pictures")
    say("few places", "jitter", "doubtful", "goes through 4 places", places=4)
    say("one place", "jitter", "wrong", "isn't moved", places=1)
    say("many pictures", "jitter", "right", "40 places", count=40)
    say("a distance", distance, "right", "100 %")
    say("no distance", distance, "doubtful", "doesn't say", without="specular_hit_distance")
    say("a distance of nothing", distance, "wrong", "no distance anywhere", change=lambda n, f: {**f, "specular_hit_distance": f["specular_hit_distance"] * 0.0})


def recorded(given: Path, where: Path) -> int:
    """What the mod recorded while recording.exe gave it the frames of this folder."""
    r, failed = rr.Recording(Path(where.read_text(encoding="utf-8"))), 0
    lines = [line.split() for line in (given / "recording.txt").read_text().split("\n") if line.startswith("frame ")]
    sizes = {role: (t.height, t.width) for role, t in r.textures.items()}
    print(f"{len(r.frames)} frames, {sizes}, {(r.folder / 'frames.bin').stat().st_size} bytes")
    ok = len(r.frames) == 8 and {"backbuffer", "hudless", "depth", "motion"} <= set(r.textures)
    for n in range(len(r.frames)):
        got = r.decode(n)
        for role, name in (("backbuffer", "picture"), ("hudless", "hudless")):
            c = got[role].astype(np.uint32)
            same = (c[..., 0] | c[..., 1] << 10 | c[..., 2] << 20 | c[..., 3] << 30) == np.fromfile(given / f"{n}.{name}", np.uint32).reshape(sizes[role])
            ok &= bool(same.all())
        ok &= bool((got["motion"] == ordered(np.fromfile(given / f"{n}.motion", np.float16).reshape(*sizes["motion"], 2), True)).all())
        ok &= bool((got["depth"][..., 0] == ordered(np.fromfile(given / f"{n}.depth", np.float32).reshape(sizes["depth"]), False)).all())
        call = r.parameters(n)
        ok &= rr.whole(call, "DLSSG.Reset") == int(lines[n][1]) and rr.whole(call, "DLSSG.DepthInverted") == int(lines[n][2]) and rr.whole(call, "DLSSG.MultiFrameCount") == 1
        ok &= abs(rr.real(call, "DLSSG.CameraNear", 0.0) - float(lines[n][4])) < 1e-6 and rr.real(call, "DLSSG.MvecScaleX", 0.0) == 1.0
        if not ok:
            print(f"FAIL frame {n}: { {role: int((got[role] != 0).sum()) for role in got} }")
            failed = 1
            break
    failed |= not ok
    print("what the mod recorded: " + ("FAIL" if failed else "every bit of what it was given"))
    r.data.close()
    return failed


def given_rr(folder: Path) -> int:
    """What a game gave ray reconstruction, by ray_reconstruction.exe, against what the mod recorded of it."""
    failed = 0

    def check(what: str, ok: bool) -> None:
        nonlocal failed
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}")

    r = rr.Recording(Path((folder / "recorded.txt").read_text(encoding="utf-8")))
    small = lambda raw, m: (raw >> m & 31) << 10 | (raw & (1 << m) - 1) << (10 - m)  # a float of 11 or 10 bits as a half
    half = lambda raw: raw.astype(np.uint16).view(np.float16).astype(np.float32)
    kinds = {10: ("<u2", 4, half), 34: ("<u2", 2, half), 54: ("<u2", 1, half), 39: ("<f4", 1, lambda v: v), 13: ("<i2", 4, lambda v: np.maximum(v / 32767.0, -1.0)),
             61: ("u1", 1, lambda v: v / 255.0), 63: ("i1", 1, lambda v: np.maximum(v / 127.0, -1.0)), 28: ("u1", 4, lambda v: v / 255.0),
             26: ("<u4", 1, lambda v: np.concatenate([half(small(v, 6)), half(small(v >> 11, 6)), half(small(v >> 22, 5)), np.ones(v.shape, np.float32)], -1))}
    roles = {p.name[2:] for p in folder.glob("0.*")}
    check(f"of ray reconstruction, eight frames: {len(r.frames)}", r.feature == "rr" and len(r.frames) == 8)
    check("all the textures: " + ", ".join(sorted(r.textures)), set(r.textures) == roles)
    check("the picture before the particles against the picture", r.textures["color_before_particles"].reference == "color")
    matrices = np.fromfile(folder / "matrices", "<f4").reshape(2, 16)
    for n in range(len(r.frames)):
        got, bad = r.decode(n), []
        for role, code in got.items():
            t = r.textures[role]
            kind, channels, as_ = kinds[t.dxgi]
            want = as_(np.fromfile(folder / f"{n}.{role}", kind).reshape(t.height, t.width, channels)).astype(np.float32)
            is_ = rr.floats(r, role, code)
            # A driver may turn whole numbers from -1 to 1 into the float beside the right one. It still has to be the same number
            same = np.rint(is_ * (32767 if t.dxgi == 13 else 127)) == np.rint(want * (32767 if t.dxgi == 13 else 127)) if t.dxgi in (13, 63) else is_ == want
            if is_.shape != want.shape or not bool(np.all(same)):
                bad.append(role)
        call = r.parameters(n)
        real, whole = (lambda name: rr.real(call, name, math.nan)), (lambda name: rr.whole(call, name, -1))
        said = {"Width": 96, "Height": 54, "OutWidth": 192, "OutHeight": 108, "DLSS.Feature.Create.Flags": 75, "DLSS.Use.HW.Depth": 1, "DLSS.Roughness.Mode": 0, "Reset": 0,
                "DLSS.Input.Color.Subrect.Base.X": 9, "DLSSD.ResponsivityMask.Subrect.Base.Y": 9}
        bad += [name for name, v in said.items() if whole(name) != v]
        bad += [name for name, v in {"Jitter.Offset.X": (n + 2) / 32, "Jitter.Offset.Y": (n + 2) / -16, "MV.Scale.X": 2.0, "MV.Scale.Y": 0.5, "DLSS.Pre.Exposure": 1.5}.items() if real(name) != v]
        bad += [name for i, name in enumerate(("WorldToViewMatrix", "ViewToClipMatrix")) if call.get(name) != matrices[i].tolist()]
        check(f"frame {n}: every bit of it" + (", but not " + ", ".join(bad) if bad else ""), not bad)
    rr.export_rr(r, folder / "play.bin", 0, 8)
    size = 32 + 8 * (28 + 128 + 4 * 96 * 54 * (4 + 1 + 2 + 4 + 1 + 4 + 4))
    check("written out for own_rr.exe -play", (folder / "play.bin").stat().st_size == size)
    first = np.fromfile(folder / "play.bin", "<f4", 96 * 54 * 4, offset=32 + 28 + 128).reshape(54, 96, 4)
    check("from where its part of the texture begins", bool((first == half(np.fromfile(folder / "0.color", "<u2").reshape(63, 105, 4)[9:, 9:])).all()))
    r.data.close()
    print(f"recording_test: {failed} failed")
    return 1 if failed else 0


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "-rr":
        return given_rr(Path(sys.argv[2]))
    if len(sys.argv) > 2:
        return recorded(Path(sys.argv[1]), Path(sys.argv[2]))
    failed = 0

    def check(what: str, ok: bool) -> None:
        nonlocal failed
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}")

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        # Codes of every kind, with sizes that end within a tile and more tiles than a chunk has, and values far off among small ones
        rng = np.random.default_rng(5)
        w, h = 325, 43
        smooth = np.add.outer(np.arange(h), np.arange(w))
        spikes = rng.random((h, w)) < 0.02
        a = np.stack([(smooth * 2 + rng.integers(0, 3, (h, w)) + spikes * rng.integers(0, 256, (h, w))) & 255, smooth & 255, np.zeros((h, w), int), np.full((h, w), 255)], -1).astype(np.int64)
        b = (a + rng.integers(-1, 2, a.shape) * (rng.random(a.shape) < 0.1)) & 255
        f32 = ordered(np.where(spikes, -1e30, np.sin(smooth * 0.01))[..., None], False)
        f16 = ordered(np.stack([np.where(spikes, 60000.0, smooth * -0.25), np.where(spikes, -0.0, 1e-7)], -1), True)
        textures = [dict(role="hudless", vk_format=37, width=w, height=h, channels=4, kinds=0x08080808, widths=[8] * 4, reference=None),
                    dict(role="backbuffer", vk_format=37, width=w, height=h, channels=4, kinds=0x08080808, widths=[8] * 4, reference="hudless"),
                    dict(role="depth", vk_format=126, width=w, height=h, channels=1, kinds=2 << 5, widths=[32], reference=None),
                    dict(role="motion", vk_format=83, width=w, height=h, channels=2, kinds=(1 << 5) | (1 << 5) << 8, widths=[16, 16], reference=None)]
        frame = {"hudless": a, "backbuffer": b, "depth": f32, "motion": f16}
        write(temp / "codes", [frame], textures, [[0.0] * len(NAMES)])
        r = rr.Recording(temp / "codes")
        got = r.decode(0)
        for role, code in frame.items():
            check(f"{role}: every code comes back", got[role].shape == code.shape and bool((got[role] == code).all()))
        check("only what is asked for, and what that is coded against", set(r.decode(0, {"backbuffer"})) == {"hudless", "backbuffer"})
        d = rr.floats(r, "depth", got["depth"])[..., 0]
        check("floats", bool((d == np.where(spikes, -1e30, np.sin(smooth * 0.01)).astype(np.float32)).all()))
        m = rr.floats(r, "motion", got["motion"])
        check("halves", bool((m == np.stack([np.where(spikes, 60000.0, smooth * -0.25), np.where(spikes, -0.0, 1e-7)], -1).astype(np.float16)).all()))

        # A game, given at half its rate. The motion textures are of half the size, in units of the whole one
        kept = len(sys.argv) > 1
        (w, h), pan, box, count = (640, 384) if kept else (320, 192), (6, 2), (-4, 2), 17 if kept else 13
        frames, textures = game(w, h, count, pan, box)
        calls = [[1.0 if n == 0 else 0.0, 1.0, 0.5, 0.5, 0.1, 1000.0, 1.0] for n in range(count)]
        write(temp / "game", frames, textures, calls, gaps={8})
        r = rr.Recording(temp / "game")
        out = Path(sys.argv[1]) if kept else temp / "out"
        given = (count + 1) // 2
        rr.export(r, out, 0, given, None, 2)
        about = (out / "recording.txt").read_text().split("\n")
        check("the sizes", about[:7] == [f"size {w} {h}", "bits 10", f"motion {w // 2} {h // 2}", f"depth {w // 2} {h // 2}", "hudless 1", "between 1", f"frames {given}"])
        check("a new beginning at the first one and at a gap", [n for n, line in enumerate(about[7:7 + given]) if line.split()[1] == "1"] == [0, 4])
        shown = np.fromfile(out / "3.picture", np.uint32).reshape(h, w)
        code = frames[6]["backbuffer"].astype(np.uint32)
        check("the pictures", bool((shown == (code[..., 0] | code[..., 1] << 10 | code[..., 2] << 20 | code[..., 3] << 30)).all()))
        truth = np.fromfile(out / "3.truth", np.uint32).reshape(h, w)
        code = frames[5]["backbuffer"].astype(np.uint32)
        check("the ones between", bool((truth == (code[..., 0] | code[..., 1] << 10 | code[..., 2] << 20 | code[..., 3] << 30)).all()))
        motion = np.fromfile(out / "3.motion", np.float16).reshape(h // 2, w // 2, 2)
        y, x = np.mgrid[0:h // 2, 0:w // 2]
        in_box = lambda t, by=0: (np.abs(2 * x + 1 - w * 0.6 - box[0] * t) < w // 10 + by) & (np.abs(2 * y + 1 - h * 0.4 - box[1] * t) < h // 8 + by)
        own, near = in_box(6, -4), in_box(6, 14)
        check("two steps of the scene's motion", bool((motion[~near] == np.array(pan) * -1.0).all()))
        check("and of the box's, up to its edge", bool((motion[own] == np.array(box) * -1.0).all()))

        rr.export(r, temp / "part", 2, 3, (160, 96), 1)
        about = (temp / "part" / "recording.txt").read_text().split("\n")
        check("a part of it, at the whole rate", about[0] == "size 160 96" and about[2] == "motion 80 48" and about[5] == "between 0" and not list((temp / "part").glob("*.truth")))
        shown = np.fromfile(temp / "part" / "1.picture", np.uint32).reshape(96, 160)
        x, y = (w - 160) // 32 * 16, (h - 96) // 32 * 16
        check("from the middle", bool(((shown & 1023) == frames[3]["backbuffer"][y:y + 96, x:x + 160, 0]).all()))
        r.data.close()
        judged(check, temp)
        judged_rr(check, temp)
    print(f"recording_test: {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
