#!/usr/bin/env python3
"""Quality metrics for benchmarks/eval512 (no torch/lpips/clip available): PSNR, SSIM, MS-SSIM, plus no-reference stats."""
import sys, os, csv, json, glob, statistics as st
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, convolve

D = sys.argv[1] if len(sys.argv) > 1 else 'benchmarks/eval512'
def load(p): return np.asarray(Image.open(p).convert('RGB'), np.float64)
def gray(a): return a @ np.array([0.299, 0.587, 0.114])
def psnr(a, b):
    m = ((a - b) ** 2).mean(); return float('inf') if m == 0 else 10 * np.log10(255 ** 2 / m)
def ssim_map(x, y, win=7):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = uniform_filter(x, win), uniform_filter(y, win)
    sxx = uniform_filter(x * x, win) - mx * mx; syy = uniform_filter(y * y, win) - my * my; sxy = uniform_filter(x * y, win) - mx * my
    cs = (2 * sxy + C2) / (sxx + syy + C2); l = (2 * mx * my + C1) / (mx * mx + my * my + C1)
    return l, cs
def ssim(a, b): l, cs = ssim_map(gray(a), gray(b)); return float((l * cs).mean())
def msssim(a, b):
    x, y = gray(a), gray(b); w = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]; out = 1.0
    for i, wi in enumerate(w):
        l, cs = ssim_map(x, y)
        out *= (max(cs.mean(), 1e-6) ** wi) if i < len(w) - 1 else (max((l * cs).mean(), 1e-6) ** wi)
        x = x[:x.shape[0] // 2 * 2, :x.shape[1] // 2 * 2].reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2).mean((1, 3))
        y = y[:y.shape[0] // 2 * 2, :y.shape[1] // 2 * 2].reshape(y.shape[0] // 2, 2, y.shape[1] // 2, 2).mean((1, 3))
    return float(out)
LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
def noref(a):
    g = gray(a); mx, mn = a.max(2), a.min(2)
    return dict(std=float(a.std()), sharp=float(convolve(g, LAP).var()), sat=float(((mx - mn) / np.maximum(mx, 1)).mean()))
GROUP = {**{p: 'simple' for p in ['p01', 'p02', 'p03']}, **{p: 'crowd' for p in ['p04', 'p05', 'p06']},
         **{p: 'text' for p in ['p07', 'p08', 'p09']}, **{p: 'portrait' for p in ['p10', 'p11']}, 'p12': 'arch'}
def items(cfg): return sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{D}/{cfg}/*.png'))
def summarize(vals): return dict(n=len(vals), mean=float(np.mean(vals)), median=float(np.median(vals)), min=float(np.min(vals)))
res = {'flat': {}, 'noref': {}, 'pairs': {}}
cfgs = [c for c in ['dmd2', 'turbo4', 'turbo4_3st', 'turbo4_nopv', 'turbo4_ggml'] if items(c)]
for c in cfgs:
    flat = []; nr = []
    for k in items(c):
        a = load(f'{D}/{c}/{k}.png'); n = noref(a); nr.append(n)
        if n['std'] < 15: flat.append(k)
    res['flat'][c] = flat
    res['noref'][c] = {m: summarize([n[m] for n in nr]) for m in ['std', 'sharp', 'sat']}
pairs = [('turbo4', 'turbo4_ggml'), ('turbo4_nopv', 'turbo4_ggml'), ('turbo4', 'turbo4_nopv'), ('turbo4_3st', 'turbo4')]
for a_cfg, b_cfg in pairs:
    if a_cfg not in cfgs or b_cfg not in cfgs: continue
    rows = []
    for k in sorted(set(items(a_cfg)) & set(items(b_cfg))):
        a, b = load(f'{D}/{a_cfg}/{k}.png'), load(f'{D}/{b_cfg}/{k}.png')
        rows.append(dict(key=k, group=GROUP[k[:3]], psnr=psnr(a, b), ssim=ssim(a, b), msssim=msssim(a, b)))
    by = {}
    for g in sorted(set(r['group'] for r in rows)):
        sub = [r for r in rows if r['group'] == g]
        by[g] = {m: summarize([r[m] for r in sub]) for m in ['psnr', 'ssim', 'msssim']}
    res['pairs'][f'{a_cfg} vs {b_cfg}'] = dict(all={m: summarize([r[m] for r in rows]) for m in ['psnr', 'ssim', 'msssim']}, by_group=by, rows=rows)
json.dump(res, open(f'{D}/quality.json', 'w'), indent=1)
for k, v in res['pairs'].items():
    a = v['all']; print(f"{k}: n={a['psnr']['n']} PSNR med {a['psnr']['median']:.2f} mean {a['psnr']['mean']:.2f} min {a['psnr']['min']:.2f} | SSIM med {a['ssim']['median']:.3f} | MS-SSIM med {a['msssim']['median']:.3f}")
print('flat images:', {c: f for c, f in res['flat'].items()})
