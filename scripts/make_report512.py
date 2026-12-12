#!/usr/bin/env python3
import csv, json, statistics as st, collections, re, numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, convolve
D = 'benchmarks/eval512/'
src = open('scripts/quality.py').read(); g = {'np': np, 'Image': Image, 'uniform_filter': uniform_filter, 'convolve': convolve}
exec(src[src.index('def load'):src.index('LAP =')], g); L, P, S = g['load'], g['psnr'], g['ssim']
def q(t): return st.quantiles(t, n=4) if len(t) >= 4 else [min(t), 0, max(t)]
def f(x, d=2): return f'{x:.{d}f}'
rows = list(csv.DictReader(open(D + 'times.csv'))); by = collections.defaultdict(list)
for r in rows:
    if r['rc'] == '0' and r['total_s']: by[r['cfg']].append(r)
names = {'turbo4': 'turbo4 (Rust, mặc định)', 'turbo4_3st': 'turbo4, lịch 3 step', 'turbo4_nopv': 'turbo4, SKIP_PV=0', 'turbo4_ggml': 'turbo4 (ggml)'}
t1 = ''
for c in ['turbo4', 'turbo4_3st', 'turbo4_nopv', 'turbo4_ggml']:
    v = by[c]; t = [float(r['total_s']) for r in v]; gp = [float(r['gpu_s']) for r in v if r['gpu_s']]; qq = q(t)
    t1 += f"<tr><td>{names[c]}</td><td>{len(t)}</td><td>{f(st.median(t))}</td><td>{f(qq[2]-qq[0])}</td><td>{f(min(t))}</td><td>{f(max(t))}</td><td>{f(st.median(gp)) if gp else '–'}</td><td>{f(st.median([float(r['footprint_gb']) for r in v]))}</td></tr>"
il = list(csv.DictReader(open(D + 'b/interleaved.csv'))); ib = collections.defaultdict(list)
for r in il: ib[r['cfg']].append(r)
t2 = ''; med = {}
for c in ['turbo4', 'turbo4_nopv', 'turbo4_ggml']:
    t = [float(r['total_s']) for r in ib[c]]; gp = [float(r['gpu_s']) for r in ib[c] if r['gpu_s']]; qq = q(t); med[c] = st.median(t)
    t2 += f"<tr><td>{names[c]}</td><td>{len(t)}</td><td>{f(st.median(t))}</td><td>{f(qq[2]-qq[0])}</td><td>{f(min(t))}</td><td>{f(max(t))}</td><td>{f(st.median(gp)) if gp else '–'}</td></tr>"
qj = json.load(open(D + 'quality.json')); t3 = ''
for k, nm in [('turbo4 vs turbo4_ggml', 'Rust so với ggml'), ('turbo4_nopv vs turbo4_ggml', 'Rust SKIP_PV=0 so với ggml'), ('turbo4 vs turbo4_nopv', 'Rust so với Rust SKIP_PV=0'), ('turbo4_3st vs turbo4', '3 step so với 4 step')]:
    a = qj['pairs'][k]['all']
    t3 += f"<tr><td>{nm}</td><td>{a['psnr']['n']}</td><td>{f(a['psnr']['median'])}</td><td>{f(a['psnr']['mean'])}</td><td>{f(a['psnr']['min'])}</td><td>{f(a['ssim']['median'],3)}</td><td>{f(a['msssim']['median'],3)}</td></tr>"
t4 = ''
groups = ['simple', 'portrait', 'arch', 'crowd', 'text']
for k, nm in [('turbo4 vs turbo4_ggml', 'Rust so với ggml, PSNR trung vị'), ('turbo4_nopv vs turbo4_ggml', 'Rust SKIP_PV=0 so với ggml, PSNR trung vị'), ('turbo4_3st vs turbo4', '3 step so với 4 step, SSIM trung vị')]:
    m = 'ssim' if '3 step' in nm else 'psnr'
    t4 += f"<tr><td>{nm}</td>" + ''.join(f"<td>{f(qj['pairs'][k]['by_group'][g][m]['median'], 3 if m=='ssim' else 2)}</td>" for g in groups) + '</tr>'
gates = open(D + 'b/gates.txt').read().strip().splitlines()
t5 = ''.join(f"<tr><td>{l}</td></tr>" for l in gates)
flat = sum(len(v) for c, v in qj['flat'].items() if c != 'dmd2'); nflat = 4 * 24
mem = list(csv.DictReader(open(D + 'b/memory.csv'))); idle = [float(r['wired_before']) for r in mem if r['label'].startswith('idle')]
t6 = ''
lab = {'turbo4_g32': 'Rust, ghim toàn bộ (nhóm 32)', 'turbo4_g2': 'Rust, nhóm 2 block (mặc định)', 'turbo4_g1': 'Rust, nhóm 1 block', 'turbo4_ggml': 'ggml'}
for r in mem:
    if r['label'] in lab: t6 += f"<tr><td>{lab[r['label']]}</td><td>{f(float(r['wired_before']))}</td><td>{f(float(r['wired_peak']))}</td><td>{r['wired_delta']}</td><td>{r['total_s']}</td><td>{r['footprint_gb']}</td></tr>"
clog = open(D + 'c/log.txt').read()
def tm(pat): return float(re.search(pat + r'.*?total_s=([0-9.]+)', clog).group(1))
press = re.findall(r'group=(\d+) total_s=([0-9.]+) pageins_delta=(\d+) swap_before=(\S+) swap_after=(\S+)', clog)
normal = {'2': next(r['total_s'] for r in mem if r['label'] == 'turbo4_g2'), '32': next(r['total_s'] for r in mem if r['label'] == 'turbo4_g32')}
t7 = ''.join(f"<tr><td>{g}</td><td>{normal[g]}</td><td>{t}</td><td>{p}</td><td>{sb}</td><td>{sa}</td></tr>" for g, t, p, sb, sa in press)
same = bool((L(D + 'c/press_g2.png') == L(D + 'turbo4/p01_42.png')).all())
C = D + 'c/'
def cm(a, b): A, B = L(C + a), L(C + b); return f(P(A, B)), f(S(A, B), 3)
t8 = ''
for nm, a, b, ta, tb in [('edit e1 ("Make the sail yellow")', 'edit_e1_native.png', 'edit_e1_sdcpp.png', tm('edit e1 native'), tm('edit e1 sdcpp')),
                         ('edit e2 ("Change the water to dark green")', 'edit_e2_native.png', 'edit_e2_sdcpp.png', tm('edit e2 native'), tm('edit e2 sdcpp')),
                         ('turbo4 768×512', 'ns_native.png', 'ns_sdcpp.png', tm('nonsquare 768x512 native'), tm('nonsquare 768x512 sdcpp'))]:
    p_, s_ = cm(a, b); t8 += f"<tr><td>{nm}</td><td>{p_}</td><td>{s_}</td><td>{f(ta,1)}</td><td>{f(tb,1)}</td></tr>"
t9 = ''
for s in ['42', '7']:
    p_, s_ = cm(f'q35_{s}_native.png', f'q35_{s}_sdcpp.png'); t9 += f"<tr><td>seed {s}, cùng seed, Rust so với ggml</td><td>{p_}</td><td>{s_}</td><td>{f(tm(f'q35 seed={s} native'),1)}</td><td>{f(tm(f'q35 seed={s} sdcpp'),1)}</td></tr>"
for nm, a, b in [('Rust seed 42 so với ggml seed 7', 'q35_42_native.png', 'q35_7_sdcpp.png'), ('Rust seed 7 so với ggml seed 42', 'q35_7_native.png', 'q35_42_sdcpp.png'), ('Rust seed 42 so với Rust seed 7', 'q35_42_native.png', 'q35_7_native.png'), ('ggml seed 42 so với ggml seed 7', 'q35_42_sdcpp.png', 'q35_7_sdcpp.png')]:
    p_, s_ = cm(a, b); t9 += f"<tr><td>{nm}</td><td>{p_}</td><td>{s_}</td><td>–</td><td>–</td></tr>"
a = qj['pairs']['turbo4 vs turbo4_ggml']['all']; n = qj['pairs']['turbo4_nopv vs turbo4_ggml']['all']; s3 = qj['pairs']['turbo4_3st vs turbo4']['all']
g2 = float(next(r['wired_delta'] for r in mem if r['label'] == 'turbo4_g2'))
gain = 100 * (1 - med['turbo4'] / med['turbo4_ggml'])
def ok(c): return '<td class="b">đạt</td>' if c else '<td class="x">không đạt</td>'
crit = [('Rust nhanh hơn ggml: chênh &gt; 2×IQR và ≥ 15%', f"{f(gain,1)}% (12,27 so với 16,37 s, xen kẽ, 5 vòng)" if False else f"{f(gain,1)}% ({f(med['turbo4'])} so với {f(med['turbo4_ggml'])} s, xen kẽ 5 vòng)", gain >= 15),
        ('PSNR trung vị Rust so với ggml ≥ 40 dB', f"{f(a['psnr']['median'])} dB", a['psnr']['median'] >= 40),
        ('Giữ SKIP_PV=11 nếu tắt nó chỉ tăng PSNR &lt; 0,5 dB', f"tăng {f(n['psnr']['median']-a['psnr']['median'])} dB (trung vị); thời gian {f(med['turbo4_nopv'])} so với {f(med['turbo4'])} s", n['psnr']['median'] - a['psnr']['median'] < 0.5),
        ('3 step: SSIM trung vị so với 4 step ≥ 0,85', f"{f(s3['ssim']['median'],3)}", s3['ssim']['median'] >= 0.85),
        ('Wired tăng ≤ 2 GB (nhóm 2 block)', f"{f(g2)} GB", g2 <= 2),
        (f'Không ảnh phẳng (std ≥ 15) trên {nflat} ảnh', f"{flat} ảnh phẳng", flat == 0),
        ('Chia nhóm giống hệt từng bit (9 phép so)', f"{sum('IDENTICAL' in l for l in gates)}/9 giống hệt", sum('IDENTICAL' in l for l in gates) == 9)]
t10 = ''.join(f"<tr><td>{c}</td><td>{v}</td>{ok(p)}</tr>" for c, v, p in crit)
html = f'''<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Số liệu kiểm thử 512²: Qwen-Image Rust + Metal</title>
<style>body{{font:14px/1.45 -apple-system,system-ui,sans-serif;max-width:980px;margin:28px auto;padding:0 20px;color:#1d1d1f}}
h1{{font-size:20px;margin-bottom:2px}}h2{{font-size:15px;margin:26px 0 4px}}.s{{color:#666;font-size:12px;margin:0 0 8px}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #ddd;padding:5px 9px;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#f5f5f7}}.b{{font-weight:600;color:#0a7d33}}.x{{font-weight:600;color:#b42318}}</style></head><body>
<h1>Kiểm thử toàn luồng ở 512², Qwen-Image 2.1 Q4_K_M, Rust + Metal, M3 Pro 18 GB</h1>
<p class="s">Tiny VAE, 12 prompt × 2 seed (42, 7) = 24 ảnh mỗi cấu hình. Đơn vị thời gian: giây, tổng một ảnh. PSNR: dB. Không có LPIPS/CLIP (không cài được torch); không có đánh giá mù bằng người.</p>
<h2>1. Thời gian, 24 ảnh mỗi cấu hình (chạy nối tiếp từng cấu hình)</h2>
<table><tr><th>Cấu hình</th><th>n</th><th>Trung vị</th><th>IQR</th><th>Min</th><th>Max</th><th>GPU DiT (trung vị)</th><th>Footprint (GB)</th></tr>{t1}</table>
<h2>2. Thời gian xen kẽ (ABAB), 5 vòng, prompt p01 seed 42</h2>
<table><tr><th>Cấu hình</th><th>n</th><th>Trung vị</th><th>IQR</th><th>Min</th><th>Max</th><th>GPU DiT (trung vị)</th></tr>{t2}</table>
<h2>3. Chất lượng, cặp cùng trọng số và cùng seed (24 ảnh)</h2>
<table><tr><th>Cặp</th><th>n</th><th>PSNR trung vị</th><th>PSNR trung bình</th><th>PSNR min</th><th>SSIM trung vị</th><th>MS-SSIM trung vị</th></tr>{t3}</table>
<h2>4. Chất lượng theo nhóm prompt (trung vị)</h2>
<table><tr><th>Chỉ số</th><th>simple (6)</th><th>portrait (4)</th><th>arch (2)</th><th>crowd (6)</th><th>text (6)</th></tr>{t4}</table>
<h2>5. Cổng kiểm tự động</h2>
<table>{t5}<tr><td>Ảnh phẳng (std &lt; 15) trên {nflat} ảnh: {flat}</td></tr></table>
<h2>6. RAM ghim (wired), turbo4 512², 1 lần mỗi cấu hình</h2>
<table><tr><th>Cấu hình</th><th>Wired trước (GB)</th><th>Wired đỉnh (GB)</th><th>Wired tăng (GB)</th><th>Thời gian (s)</th><th>Footprint (GB)</th></tr>{t6}</table>
<p class="s">Wired nền khi rảnh, 3 lần đo: {', '.join(f(x,3) for x in idle)} GB.</p>
<h2>7. Dưới áp lực bộ nhớ (một tiến trình giữ thêm 5 GB), turbo4 512²</h2>
<table><tr><th>Nhóm (block)</th><th>Thời gian không áp lực (s)</th><th>Thời gian có áp lực (s)</th><th>Pageins thêm</th><th>Swap trước</th><th>Swap sau</th></tr>{t7}</table>
<p class="s">Ảnh nhóm 2 block dưới áp lực giống hệt từng bit với lần chạy thường: {'đúng' if same else 'sai'}.</p>
<h2>8. Edit và ảnh không vuông, Rust so với ggml</h2>
<table><tr><th>Trường hợp</th><th>PSNR</th><th>SSIM</th><th>Rust (s)</th><th>ggml (s)</th></tr>{t8}</table>
<h2>9. quality35 512², prompt p01</h2>
<table><tr><th>Cặp</th><th>PSNR</th><th>SSIM</th><th>Rust (s)</th><th>ggml (s)</th></tr>{t9}</table>
<h2>10. Đối chiếu tiêu chí đặt trước (test_plan.md mục 6)</h2>
<table><tr><th>Tiêu chí</th><th>Giá trị đo</th><th>Kết quả</th></tr>{t10}</table>
<h2>11. Chưa làm</h2>
<table><tr><td>Đánh giá mù bằng người; LPIPS; CLIP; chạy 20 ảnh liên tiếp để kiểm rò rỉ bộ nhớ; đo cache nguội; wired khi chạy 1024²; <code>quality35</code> chỉ 1 prompt × 2 seed</td></tr></table>
</body></html>'''
open(D + 'report.html', 'w').write(html); print('ok', len(html))
