#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Whether the network of the mod's own ray reconstruction is better off when single sparks are limited before it sees the picture. Trial, for job 53.
#
# usage: sparks.py folder_of_the_scripts weights.vkoidnw
#
# The scene is reference.py's. A part of its light comes by few rays, each of which brings much: so the picture stays right on average. What the network
# makes of it is compared with the clean picture, with a limit of so many times the light that its cell of 8x8 has, and without.
import sys
import tempfile
import numpy as np
import reference as r

IN, OUT, FRAMES = r.IN, r.OUT, 12
Y = np.array([0.2126, 0.7152, 0.0722])
lum = lambda a: np.tensordot(Y, a, 1)

def surfaces(f):
  z = np.asarray(f['depth'])[0]
  n = f['normal'] / np.maximum(np.linalg.norm(f['normal'], axis=0), 1e-6)
  return z, n, np.maximum(lum(f['albedo']) + lum(f['specular']), 0.02), f['roughness'][0]

def cell_light(light, z, n):
  """The mean of each pixel's cell and the cells round it, on its own surface."""
  H, W = light.shape
  out = np.zeros_like(light)
  for y in range(H):
    for x in range(W):
      y0, x0 = max(y - 6, 0), max(x - 6, 0)
      s = np.s_[y0:y + 7, x0:x + 7]
      same = (np.abs(z[s] - z[y, x]) <= 0.1 * np.maximum(np.abs(z[s]), abs(z[y, x]))) & (np.tensordot(n[:, y, x], n[(slice(None),) + s], 1) > 0.9)
      out[y, x] = light[s][same].mean() if same.any() else light[y, x]
  return out

def limit(f, most):
  z, n, albedo, rough = surfaces(f)
  light = lum(f['color']) / albedo
  around = cell_light(light, z, n)
  t = np.clip((rough - 0.08) / 0.22, 0, 1)
  t = t * t * (3 - 2 * t)
  shines = lum(f['albedo']) + lum(f['specular']) < 0.02
  top = np.where(shines | (t <= 0), np.inf, most * around / np.maximum(t, 1e-6))
  by = np.where(light > top, top / np.maximum(light, 1e-9), 1.0)
  return dict(f, color=(f['color'] * by).astype(np.float32)), float(np.mean(by < 1)), float((lum(f['color']) * by).sum() / lum(f['color']).sum())

def main():
  tensors = dict(r.read_packed(sys.argv[2]))
  for kind in ('weight', 'scale', 'bias'):
    t = tensors['dec0.fe_conv.' + kind]
    tensors['dec0.fe_conv.' + kind] = np.concatenate([t[:56], t[64:]])
  with tempfile.TemporaryDirectory() as folder:
    r.gen_sequence.generate(folder, *IN, OUT, FRAMES)
    frames = [(f, j) for f, j, _, _, _ in r.theirs.read_sequence(folder)]
    clean = [r.theirs.read_pfm('%s/%04d_clean.pfm' % (folder, i)) for i in range(FRAMES)]
  ys, xs = ((np.arange(IN[1]) + 0.5) * OUT[1] / IN[1]).astype(int), ((np.arange(IN[0]) + 0.5) * OUT[0] / IN[0]).astype(int)
  f = frames[0][0]
  print({k: (v.shape, float(np.min(v)), float(np.mean(v)), float(np.max(v))) for k, v in f.items() if hasattr(v, 'shape')})
  l = lum(f['color']) / np.maximum(lum(clean[0][:, ys][:, :, xs]), 1e-6)
  print('its own noise: times the clean light, 50/90/99/99.9 %%: %s' % np.percentile(l, [50, 90, 99, 99.9]).round(2))
  off = lambda a, c: np.sqrt(np.mean((np.minimum(a, 4) - np.minimum(c, 4)) ** 2))
  tone = lambda a: np.log1p(np.maximum(a, 0) * 4)
  for part, often in ((0.0, 1.0), (0.05, 0.004), (0.1, 0.004), (0.2, 0.004), (0.1, 0.001), (0.2, 0.02)):
    for most in (None, 4, 8, 16, 32):
      rms, logs, worst, bias, flick, touched, kept = [], [], [], [], [], [], []
      for seed in range(2):
        dice = np.random.default_rng(100 + seed)
        net = r.theirs.TemporalDenoiser(tensors, IN[::-1], OUT[::-1])
        last = None
        for i, (frame, jitter) in enumerate(frames):
          low = clean[i][:, ys][:, :, xs]
          hit = dice.random(low.shape[1:]) < often
          given = frame if part == 0 else dict(frame, color=(frame['color'] * (1 - part) + low * hit * part / often).astype(np.float32))
          if most:
            given, t, k = limit(given, most)
            touched.append(t), kept.append(k)
          image, _ = net.denoise(given, jitter)
          if i < 3:
            continue
          rms.append(off(image, clean[i])), logs.append(np.sqrt(np.mean((tone(image) - tone(clean[i])) ** 2)))
          worst.append(np.percentile(np.abs(tone(image) - tone(clean[i])), 99.5)), bias.append(image.sum() / clean[i].sum() - 1)
          if last is not None:
            flick.append(np.mean(np.abs((tone(image) - tone(clean[i])) - last)))
          last = tone(image) - tone(clean[i])
      print('%4.0f %% of the light by one pixel in %5.0f, limit %4s: off %.4f, log %.4f, worst half %% %.3f, bias %+.3f, flicker %.4f%s' % (100 * part, 1 / often, most or 'none',
        np.mean(rms), np.mean(logs), np.mean(worst), np.mean(bias), np.mean(flick), '' if not most else ', touched %.2f %%, kept %.1f %% of the light' % (100 * np.mean(touched), 100 * np.mean(kept))), flush=True)

if __name__ == '__main__':
  main()
