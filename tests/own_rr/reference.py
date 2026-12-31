#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# What the mod's own ray reconstruction (src/rr/KpuFilter.h) has to give, by the reference of vk_oidn, whose scripts (Apache-2.0) are downloaded for it:
# tests/scripts/kpunet_reference.py and gen_sequence.py of https://github.com/nvpro-samples/vk_oidn. Here is only what reads its packed weights, and what
# puts a random input for the network and a short sequence into one file for own_rr.exe.
#
# usage: reference.py folder_of_the_scripts weights.vkoidnw out.bin [folder]
#
# folder: the same sequence once more, as the mod's button would have recorded it from a game, and what the pictures have to be (wanted.bin), for
# own_rr.exe -play

import struct
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import gen_sequence
import kpunet_reference as theirs

f32 = np.float32
NET = (80, 48)                 # of the network alone
IN, OUT = (96, 64), (156, 100) # of the sequence, width and height
FRAMES = 6
NEAR = 0.05

def read_packed(path):
  """The tensors of a .vkoidnw, as they were before pack_kpunet_weights.py packed them."""
  with open(path, 'rb') as f:
    data = f.read()
  if data[:8] != b'VKOIDNK1':
    raise ValueError('not the weights of a viewport filter: ' + path)
  count, = struct.unpack_from('<I', data, 16)
  base, _ = struct.unpack_from('<QQ', data, 40)
  tensors = {}
  for i in range(count):
    name, kind, O, I, KH, KW, offset, size = struct.unpack_from('<32s7I', data, 64 + 64 * i)
    name = name.split(b'\0')[0].decode()
    v = np.frombuffer(data, [np.int8, np.float16, f32][kind], size // [1, 2, 4][kind], base + offset)
    wide = 16 if name.startswith('embed.') else 32
    if name.endswith('.weight'):
      n, k = (O + 15) // 16, (I + wide - 1) // wide
      v = v.reshape(k, KH * KW, n, wide, 16).transpose(2, 4, 0, 3, 1).reshape(n * 16, k * wide, KH, KW)
      tensors[name] = v[:O, :I]
    elif name.endswith('.scale'):
      v = v.reshape(-1, 2, 16, 16)
      tensors[name] = v[:, 0, 0].reshape(-1)[:O]
      tensors[name[:-5] + 'bias'] = v[:, 1, 0].reshape(-1)[:O]
    elif name.endswith('.bias'):
      tensors[name] = v.reshape(-1, 16, 16)[:, 0].reshape(-1)[:O]
    else:
      tensors[name] = v
  return tensors

class Alone(theirs.Network):
  """The network without its embedding."""
  def embed(self, x):
    return x

def network(tensors, out):
  # Most codes are small, some are none and some the largest, as they are in the network
  embed = np.clip(np.random.default_rng(1).normal(24, 60, (128, NET[1], NET[0])), 0, 255).astype(np.uint8)
  net = Alone(tensors)
  net.forward(embed)
  out.write(np.ascontiguousarray(embed.reshape(4, 32, NET[1], NET[0]).transpose(0, 2, 3, 1)).tobytes())
  for level in range(5):
    f = net.out['feat%d' % level]
    channels = 32 if level == 0 else 16
    print('level %d: %d x %d, %d features, %.1f%% of the codes are 0' % (level, f.shape[2], f.shape[1], len(f), 100 * np.mean(f == 0)))
    f = np.concatenate([f, np.zeros((channels - len(f),) + f.shape[1:], np.uint8)])
    out.write(np.ascontiguousarray(f.transpose(1, 2, 0)).tobytes())

def record(folder, frames, images):
  """As a game has it: a picture that is multiplied by an exposure, near / distance as depth, vectors that are shares of the picture and have the jitter in
  them, normals from 0 to 1 with the roughness beside them, and all of it in a corner of larger textures."""
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'end_to_end'))
  import recording_test
  floats = lambda a: recording_test.ordered(a, False)
  w, h, exposure, corner = *IN, 2.5, (5, 3)
  def larger(a):
    b = np.full((h + corner[1], w + corner[0], a.shape[2]), 0.5)
    b[corner[1]:, corner[0]:] = a
    return b
  made, last = [], None
  for frame, jitter, _, _ in frames:
    part = {k: np.asarray(v, np.float64).transpose(1, 2, 0) for k, v in frame.items() if getattr(v, 'ndim', 0) == 3}
    with np.errstate(divide='ignore', invalid='ignore'):
      depth = np.where(np.isfinite(part['depth']), NEAR / part['depth'], 0.0)
    moved = np.zeros(2) if last is None else np.array(jitter) - last
    last = np.array(jitter)
    one = np.ones((h, w, 1))
    normal = np.concatenate([part['normal'][..., :3] * 0.4 + 0.5, part['roughness'][..., :1]], -1)
    made.append({'color': floats(larger(np.concatenate([part['color'] * exposure, one], -1))), 'depth': floats(larger(depth)),
                 'motion': floats(larger((part['motion'][..., :2] - moved) / IN)), 'normals': np.rint(np.clip(larger(normal), 0, 1) * 65535).astype(np.int64),
                 'diffuse_albedo': floats(larger(np.concatenate([part['albedo'], one], -1))), 'specular_albedo': floats(larger(np.concatenate([part['specular'], one], -1)))})
  kind = lambda role, n, format: dict(role=role, vk_format=format, width=w + corner[0], height=h + corner[1], channels=n, kinds=sum((16 if role == 'normals' else 64) << (8 * c) for c in range(n)),
                                      widths=[16 if role == 'normals' else 32] * n, reference=None)
  textures = [kind('color', 4, 109), kind('depth', 1, 126), kind('motion', 2, 103), kind('normals', 4, 91), kind('diffuse_albedo', 4, 109), kind('specular_albedo', 4, 109)]
  always = {'Width': w, 'Height': h, 'OutWidth': OUT[0], 'OutHeight': OUT[1], 'DLSS.Feature.Create.Flags': 1 | 2 | 4 | 8, 'DLSS.Use.HW.Depth': 1, 'DLSS.Roughness.Mode': 1,
            'MV.Scale.X': w, 'MV.Scale.Y': h, 'DLSS.Pre.Exposure': exposure}
  for name in ('Color', 'Depth', 'MV', 'Normals', 'DiffuseAlbedo', 'SpecularAlbedo'):
    always.update({'DLSS.Input.%s.Subrect.Base.%s' % (name, v): corner[i] for i, v in enumerate('XY')})
  names = [*always, 'Reset', 'Jitter.Offset.X', 'Jitter.Offset.Y']
  calls = [[*always.values(), float(i == 0), *map(float, frame[1])] for i, frame in enumerate(frames)]
  recording_test.write(Path(folder), made, textures, calls, names=names, feature='rr',
                       matrices={'WorldToViewMatrix': [f[2].ravel().tolist() for f in frames], 'ViewToClipMatrix': [f[3].ravel().tolist() for f in frames]})
  with open(Path(folder) / 'wanted.bin', 'wb') as f:
    f.write(struct.pack('<3I', *OUT, len(images)))
    for image in images:
      f.write(np.ascontiguousarray(image.transpose(1, 2, 0)).astype('<f4').tobytes())

def sequence(tensors, out, recorded):
  # vk_oidn has two unused features between the first 14 of the finest level and the others
  tensors = dict(tensors)
  for kind in ('weight', 'scale', 'bias'):
    t = tensors['dec0.fe_conv.' + kind]
    tensors['dec0.fe_conv.' + kind] = np.concatenate([t[:56], t[64:]])
  frames, images = [], []
  denoiser = theirs.TemporalDenoiser(tensors, IN[::-1], OUT[::-1])
  with tempfile.TemporaryDirectory() as folder:
    gen_sequence.generate(folder, *IN, OUT, FRAMES)
    for i, (frame, jitter, _, _, _) in enumerate(theirs.read_sequence(folder)):
      history, hidden = denoiser.history, denoiser.hidden # of the picture before
      image, between = denoiser.denoise(frame, jitter)
      clean = theirs.read_pfm('%s/%04d_clean.pfm' % (folder, i))
      camera = gen_sequence.Camera(min(i, FRAMES // 2) / 16., IN[0] / IN[1])
      view, clip = np.eye(4), np.zeros((4, 4)) # v' = v * M
      view[:3, :3] = camera.rot.T
      view[3, :3] = -camera.pos @ camera.rot.T
      clip[0, 0], clip[1, 1], clip[2, 3], clip[3, 2] = 1 / (camera.aspect * 0.6), 1 / 0.6, 1, NEAR
      frames.append((frame, jitter, view, clip))
      images.append(image)
      out.write(np.array(jitter, '<f4').tobytes() + view.astype('<f4').tobytes() + clip.astype('<f4').tobytes())
      for name in ('color', 'albedo', 'specular', 'normal', 'roughness', 'depth', 'motion'):
        out.write(np.ascontiguousarray(frame[name].transpose(1, 2, 0)).astype('<f4').tobytes())
      out.write(np.ascontiguousarray(image.transpose(1, 2, 0)).astype('<f4').tobytes())
      out.write(np.ascontiguousarray(clean.transpose(1, 2, 0)).astype('<f4').tobytes())
      # What is between, and the picture before that it comes of: so each picture is compared by itself
      for part in (history, hidden, between['exposure'][None, None], between['guide'], between['warped'], between['warped_hidden'], between['hidden']):
        out.write(np.ascontiguousarray(part.transpose(1, 2, 0)).astype('<f4').tobytes())
      noisy = frame['color'][:, np.arange(OUT[1]) * IN[1] // OUT[1]][:, :, np.arange(OUT[0]) * IN[0] // OUT[0]]
      off = lambda a: np.sqrt(np.mean((np.minimum(a, 4) - np.minimum(clean, 4)) ** 2))
      print('frame %d: %.4f off from the clean picture, the noisy one %.4f' % (i, off(image), off(noisy)))
  if recorded:
    record(recorded, frames, images)

def main():
  tensors = read_packed(sys.argv[2])
  with open(sys.argv[3], 'wb') as out:
    out.write(struct.pack('<9I', 0x3252524B, *NET, *IN, *OUT, FRAMES, 0))
    network(tensors, out)
    sequence(tensors, out, sys.argv[4] if len(sys.argv) > 4 else None)

if __name__ == '__main__':
  main()
