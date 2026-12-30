#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# What the mod's own ray reconstruction (src/rr/KpuFilter.h) has to give, by the reference of vk_oidn, whose scripts (Apache-2.0) are downloaded for it:
# tests/scripts/kpunet_reference.py and gen_sequence.py of https://github.com/nvpro-samples/vk_oidn. Here is only what reads its packed weights, and what
# puts a random input for the network and a short sequence into one file for own_rr.exe.
#
# usage: reference.py folder_of_the_scripts weights.vkoidnw out.bin

import struct
import sys
import tempfile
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

def without_what_was_in_front(denoiser, frame, jitter):
  """This mod's change (KpuFrame.hlsl, stage 4): where the surface wasn't seen in the picture before, nothing of that one is kept. Leaves the denoiser as it was."""
  state = dict(vars(denoiser))
  temporal_input, temporal_color = theirs.temporal_input, theirs.temporal_color
  keep = []
  def looked(frame, exposure, motion, guide, history, hidden, jitter, size):
    rows, cols = theirs.source_position(size, IN[::-1], jitter)
    r = np.clip(np.floor(rows).astype(np.int64), 0, IN[1] - 1)[:, None]
    c = np.clip(np.floor(cols).astype(np.int64), 0, IN[0] - 1)[None]
    keep.append(np.clip(guide[2].astype(f32)[r, c] * 2, 0, 1))
    return temporal_input(frame, exposure, motion, guide, history, hidden, jitter, size)
  try:
    theirs.temporal_input = looked
    theirs.temporal_color = lambda color, feat, warped, hidden, jitter, scale: temporal_color(color, feat, warped, hidden, jitter, f32(scale) * keep[0])
    return denoiser.denoise(frame, jitter)[0]
  finally:
    theirs.temporal_input, theirs.temporal_color = temporal_input, temporal_color
    vars(denoiser).clear()
    vars(denoiser).update(state)

def sequence(tensors, out):
  # vk_oidn has two unused features between the first 14 of the finest level and the others
  tensors = dict(tensors)
  for kind in ('weight', 'scale', 'bias'):
    t = tensors['dec0.fe_conv.' + kind]
    tensors['dec0.fe_conv.' + kind] = np.concatenate([t[:56], t[64:]])
  denoiser = theirs.TemporalDenoiser(tensors, IN[::-1], OUT[::-1])
  with tempfile.TemporaryDirectory() as folder:
    gen_sequence.generate(folder, *IN, OUT, FRAMES)
    for i, (frame, jitter, _, _, _) in enumerate(theirs.read_sequence(folder)):
      history, hidden = denoiser.history, denoiser.hidden # of the picture before
      fresh = without_what_was_in_front(denoiser, frame, jitter)
      image, between = denoiser.denoise(frame, jitter)
      clean = theirs.read_pfm('%s/%04d_clean.pfm' % (folder, i))
      camera = gen_sequence.Camera(min(i, FRAMES // 2) / 16., IN[0] / IN[1])
      view, clip = np.eye(4), np.zeros((4, 4)) # v' = v * M
      view[:3, :3] = camera.rot.T
      view[3, :3] = -camera.pos @ camera.rot.T
      clip[0, 0], clip[1, 1], clip[2, 3], clip[3, 2] = 1 / (camera.aspect * 0.6), 1 / 0.6, 1, NEAR
      out.write(np.array(jitter, '<f4').tobytes() + view.astype('<f4').tobytes() + clip.astype('<f4').tobytes())
      for name in ('color', 'albedo', 'specular', 'normal', 'roughness', 'depth', 'motion'):
        out.write(np.ascontiguousarray(frame[name].transpose(1, 2, 0)).astype('<f4').tobytes())
      out.write(np.ascontiguousarray(image.transpose(1, 2, 0)).astype('<f4').tobytes())
      out.write(np.ascontiguousarray(clean.transpose(1, 2, 0)).astype('<f4').tobytes())
      # What is between, and the picture before that it comes of: so each picture is compared by itself
      for part in (history, hidden, between['exposure'][None, None], between['guide'], between['warped'], between['warped_hidden'], between['hidden']):
        out.write(np.ascontiguousarray(part.transpose(1, 2, 0)).astype('<f4').tobytes())
      out.write(np.ascontiguousarray(fresh.transpose(1, 2, 0)).astype('<f4').tobytes())
      noisy = frame['color'][:, np.arange(OUT[1]) * IN[1] // OUT[1]][:, :, np.arange(OUT[0]) * IN[0] // OUT[0]]
      off = lambda a: np.sqrt(np.mean((np.minimum(a, 4) - np.minimum(clean, 4)) ** 2))
      print('frame %d: %.4f off from the clean picture, the noisy one %.4f' % (i, off(image), off(noisy)))

def main():
  tensors = read_packed(sys.argv[2])
  with open(sys.argv[3], 'wb') as out:
    out.write(struct.pack('<9I', 0x3252524B, *NET, *IN, *OUT, FRAMES, 0))
    network(tensors, out)
    sequence(tensors, out)

if __name__ == '__main__':
  main()
