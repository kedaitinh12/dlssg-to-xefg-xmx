#!/usr/bin/env python3
# Copyright 2026 NVIDIA Corporation
# Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
# SPDX-License-Identifier: Apache-2.0
#
# What the integer network of src/rr/KpuNet.hlsl has to give, by the reference of vk_oidn (tests/scripts/kpunet_reference.py,
# https://github.com/nvpro-samples/vk_oidn): accumulate to Network are its functions, unchanged but for the embedding, which isn't here. Changed
# for this mod: it reads vk_oidn's packed weights, and writes them as KpuNet.hlsl reads them, with an input and the features that come of it.
#
# usage: reference.py weights.vkoidnw out.bin [width height]
# out.bin: 8 numbers (magic, the size of the input, bytes of the weights, of the input, of the 5 features), the weights' places, and those

import struct
import sys
import numpy as np

f32, f64 = np.float32, np.float64

def accumulate(x, weight):
  """s32 accumulators of a 'same' convolution with zero padding. float64 products are exact."""
  C, H, W = x.shape
  O, _, K, _ = weight.shape
  P = K // 2
  padded = np.zeros((C, H + 2 * P, W + 2 * P), f32)
  padded[:, P : P + H, P : P + W] = x
  acc = np.zeros((O, H * W), f64)
  for kh in range(K):
    for kw in range(K):
      tap = padded[:, kh : kh + H, kw : kw + W].reshape(C, -1).astype(f64)
      acc += weight[:, :, kh, kw].astype(f64) @ tap
  return acc.reshape(O, H, W).astype(np.int32)

def e3m4_encode(v):
  """8-bit floating-point codes of values in units of the smallest step (1/32)."""
  mag = np.minimum(np.abs(v).astype(f64), 1984)
  shift = sum((mag >= (16 << (e - 1))).astype(np.int64) for e in range(2, 8))
  code = (shift << 4) + np.rint(mag / (1 << shift)).astype(np.int64)
  return np.where(np.signbit(v), code + 128, code).astype(np.uint8)

def pixel_shuffle(x):
  C, H, W = x.shape
  return x.reshape(C // 4, 2, 2, H, W).transpose(0, 3, 1, 4, 2).reshape(C // 4, 2 * H, 2 * W)

def max_pool(x):
  C, H, W = x.shape
  return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))

def upsample_add(x, skip):
  up = x.repeat(2, axis=1).repeat(2, axis=2)
  return np.minimum(up.astype(np.int32) + skip, 255).astype(np.uint8)

class Network:
  def __init__(self, tensors):
    self.t = tensors
    self.out = {} # all intermediate tensors

  def scaled(self, x, name):
    t = self.t
    acc = accumulate(x, t[name + '.weight']).astype(f32)
    return acc * t[name + '.scale'][:, None, None] + t[name + '.bias'][:, None, None]

  def conv(self, x, name, residual=None):
    v = self.scaled(x, name)
    if residual is not None:
      v = v + residual.astype(f32) * self.t[name + '.residual_scale'][0]
    return np.clip(np.rint(v), 0, 255).astype(np.uint8) # round to nearest even; also the ReLU

  def features(self, x, block, level):
    self.out['feat%d' % level] = pixel_shuffle(e3m4_encode(self.scaled(x, block + '.fe_conv')))

  def mlp(self, x, block):
    spat = self.out[block + '.spat'] = self.conv(x, block + '.spat_conv')
    expd = self.conv(spat, block + '.expd_conv')
    return self.conv(expd, block + '.proj_conv', residual=spat)

  def forward(self, embed):
    o = self.out
    o['embed'] = embed
    o['enc0'] = max_pool(self.mlp(o['embed'], 'enc0'))
    o['enc1'] = max_pool(self.mlp(o['enc0'], 'enc1'))
    o['enc2'] = max_pool(self.mlp(o['enc1'], 'enc2'))
    o['enc3'] = max_pool(self.mlp(o['enc2'], 'enc3'))
    o['enc4a'] = self.conv(o['enc3'], 'enc4a.spat_conv')
    o['enc4b'] = self.conv(o['enc4a'], 'enc4b.spat_conv')
    self.features(o['enc4b'], 'enc4b', 4)
    up = o['enc4b']
    for level, skip in ((3, 'enc2'), (2, 'enc1'), (1, 'enc0')):
      block = 'dec%d' % level
      up = o[block] = self.mlp(upsample_add(up, o[skip]), block)
      self.features(up, block, level)
    # The finest block has no projection: its feature head reads the expansion
    o['dec0.spat'] = self.conv(upsample_add(up, o['embed']), 'dec0.spat_conv')
    self.features(self.conv(o['dec0.spat'], 'dec0.expd_conv'), 'dec0', 0)

def read_packed(path):
  """The tensors of vk_oidn's file (tools/pack_kpunet_weights.py), as they were before it packed them."""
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
    if name.startswith('embed.'):
      continue
    if name.endswith('.weight'):
      n, k = (O + 15) // 16, (I + 31) // 32
      v = v.reshape(k, KH * KW, n, 32, 16).transpose(2, 4, 0, 3, 1).reshape(n * 16, k * 32, KH, KW)
      tensors[name] = v[:O, :I]
    elif name.endswith('.scale'):
      v = v.reshape(-1, 2, 16, 16)
      tensors[name] = v[:, 0, 0].reshape(-1)[:O]
      tensors[name[:-5] + 'bias'] = v[:, 1, 0].reshape(-1)[:O]
    else:
      tensors[name] = v
  return tensors

CONVS = ['enc0.spat', 'enc0.expd', 'enc0.proj', 'enc1.spat', 'enc1.expd', 'enc1.proj', 'enc2.spat', 'enc2.expd', 'enc2.proj',
  'enc3.spat', 'enc3.expd', 'enc3.proj', 'enc4a.spat', 'enc4b.spat', 'enc4b.fe', 'dec3.spat', 'dec3.expd', 'dec3.proj', 'dec3.fe',
  'dec2.spat', 'dec2.expd', 'dec2.proj', 'dec2.fe', 'dec1.spat', 'dec1.expd', 'dec1.proj', 'dec1.fe', 'dec0.spat', 'dec0.expd', 'dec0.fe']

def pack(tensors):
  """The convolutions' weights in the order of CONVS as KpuNet.hlsl reads them, and the residuals' scales."""
  data, places, residuals = b'', [], []
  for name in CONVS:
    w, scale, bias = (tensors[name + '_conv.' + k] for k in ('weight', 'scale', 'bias'))
    least = 64 if name.endswith('.fe') else 32 # the features come in 64s
    O = -(-len(w) // least) * least
    w = np.concatenate([w, np.zeros((O - len(w),) + w.shape[1:], np.int8)])
    scale, bias = (np.concatenate([v, np.zeros(O - len(v), f32)]) for v in (scale, bias))
    _, I, KH, KW = w.shape
    places.append(len(data))
    data += np.ascontiguousarray(w.reshape(O // 32, 32, I // 32, 32, KH * KW).transpose(0, 2, 4, 1, 3)).tobytes()
    places.append(len(data))
    offset = 128 * w.astype(np.int32).sum(axis=(1, 2, 3))
    for n in range(0, O, 32):
      data += scale[n:n + 32].astype('<f4').tobytes() + bias[n:n + 32].astype('<f4').tobytes() + offset[n:n + 32].astype('<i4').tobytes()
    if name.endswith('.proj'):
      residuals.append(float(tensors[name + '_conv.residual_scale'][0]))
  return data, places, residuals

def main():
  tensors = read_packed(sys.argv[1])
  width, height = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (80, 48)
  # Most codes are small, some are none and some the largest, as they are in the network
  embed = np.clip(np.random.default_rng(1).normal(24, 60, (128, height, width)), 0, 255).astype(np.uint8)
  network = Network(tensors)
  network.forward(embed)
  data, places, residuals = pack(tensors)
  codes = np.full((4, height + 2, width + 2, 32), 0x80, np.uint8)
  codes[:, 1:-1, 1:-1] = embed.reshape(4, 32, height, width).transpose(0, 2, 3, 1) ^ 0x80
  features = b''
  for level in range(5):
    f = network.out['feat%d' % level]
    channels = 32 if level == 0 else 16
    f = np.concatenate([f, np.zeros((channels - len(f),) + f.shape[1:], np.uint8)])
    features += np.ascontiguousarray(f.transpose(1, 2, 0)).tobytes()
  with open(sys.argv[2], 'wb') as out:
    out.write(struct.pack('<8I', 0x5552504B, width, height, len(data), codes.size, len(features), len(places), len(residuals)))
    out.write(struct.pack('<%dI' % len(places), *places) + struct.pack('<%df' % len(residuals), *residuals))
    out.write(data + codes.tobytes() + features)
  for level in range(5):
    f = network.out['feat%d' % level]
    print('level %d: %d x %d, %d features, %.1f%% of the codes are 0' % (level, f.shape[2], f.shape[1], len(f), 100 * np.mean(f == 0)))

if __name__ == '__main__':
  main()
