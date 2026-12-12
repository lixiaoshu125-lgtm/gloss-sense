# 批量渲染全部材质样本，做完把 jpg 打包进「交回」文件夹（每包 < 25MB，方便传）。
# 用法：python run_all.py [--blender blender.exe路径] [--out 输出目录] [--samples 512] [--width 1600] [--only 材质1,材质2] [--list]
# 已经渲好的会跳过，中断了重跑同一句接着做。进度写在 输出目录/进度.txt。
import argparse, glob, os, subprocess, sys, time, zipfile

MATS = ['brushed_al', 'anodized', 'chrome', 'titanium', 'gunmetal', 'copper', 'gold',
        'plastic_matte', 'plastic_gloss', 'frosted', 'acrylic', 'silicone',
        'glass', 'glass_frosted', 'lens_coated', 'carbon', 'ceramic', 'carpaint', 'leather', 'fabric',
        'pcb_green', 'pcb_black', 'wafer', 'cpu', 'fpc']
ENVS = ['studio', 'interior']
VIEWS = ['wide', 'macro']
# 电子硬件另外三种冷调棚拍（高端电子产品广告那种）：暗底冷白 / 青蓝科技 / 冷白高调
ELEC = ['pcb_green', 'pcb_black', 'wafer', 'cpu', 'fpc']
PRO = ['pro_dark', 'pro_teal', 'pro_bright']
# 网页第 2-6 组「光」的对照图：(材质, 布光, 机位)
LIGHT = [('gloss_dark', 'L_hard', 'wide'), ('gloss_dark', 'L_soft', 'wide'),
         ('satin_grey', 'L_front', 'wide'), ('satin_grey', 'L_side', 'wide'), ('satin_grey', 'L_back', 'wide'), ('satin_grey', 'L_top', 'wide'),
         ('satin_grey', 'L_r2', 'wide'), ('satin_grey', 'L_r4', 'wide'), ('satin_grey', 'L_r16', 'wide'),
         ('gloss_dark', 'L_win_bad', 'win'), ('gloss_dark', 'L_win_ok', 'win'),
         ('plastic_gloss', 'L_day', 'alt1'), ('plastic_gloss', 'L_sunset', 'alt2'), ('plastic_gloss', 'L_day', 'alt2'), ('plastic_gloss', 'L_day', 'alt3')]
HERE = os.path.dirname(os.path.abspath(__file__))


def find_blender():
    pats = [r'C:\Program Files\Blender Foundation\Blender *\blender.exe',
            r'C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe',
            os.path.expanduser(r'~\AppData\Local\Programs\Blender Foundation\Blender *\blender.exe')]
    hits = sorted(h for p in pats for h in glob.glob(p))
    return hits[-1] if hits else None


ap = argparse.ArgumentParser()
ap.add_argument('--blender'); ap.add_argument('--out', default=os.path.join(HERE, 'out'))
ap.add_argument('--samples', type=int, default=512); ap.add_argument('--width', type=int, default=1600)
ap.add_argument('--only'); ap.add_argument('--list', action='store_true')
ap.add_argument('--set', default='all', choices=['mats', 'light', 'all'], help='mats = 材质库，light = 光的对照，all = 都渲')
a = ap.parse_args()
if a.list:
    print('\n'.join(MATS)); sys.exit()
bl = a.blender or find_blender()
if not bl or not os.path.exists(bl):
    sys.exit('找不到 Blender：用 --blender 指定 blender.exe 的完整路径')
mats = a.only.split(',') if a.only else MATS
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, '进度.txt'), 'a', encoding='utf-8')
jobs = ([(m, e, v) for m in mats for e in ENVS + (PRO if m in ELEC else []) for v in VIEWS] if a.set in ('mats', 'all') else []) + \
       ([j for j in LIGHT if not a.only or j[0] in mats] if a.set in ('light', 'all') else [])
t_all = time.time()
for i, (m, e, v) in enumerate(jobs, 1):
    png = os.path.join(a.out, f'{m}_{e}_{v}.png')
    if os.path.exists(png) and os.path.exists(png[:-4] + '.jpg'):
        continue
    t0 = time.time()
    p = subprocess.run([bl, '-b', '--factory-startup', '-P', os.path.join(HERE, 'render_material.py'), '--',
                        m, e, v, png, str(a.samples), str(a.width)], capture_output=True, text=True, errors='replace')
    dev = next((l for l in p.stdout.splitlines() if l.startswith('DEVICE')), 'DEVICE ?')
    ok = os.path.exists(png)
    line = f'{time.strftime("%H:%M:%S")} [{i}/{len(jobs)}] {m} {e} {v} {"OK" if ok else "失败"} {time.time() - t0:.0f}s {dev}'
    print(line, flush=True); log.write(line + '\n'); log.flush()
    if not ok:
        log.write((p.stdout[-2000:] + '\n' + p.stderr[-2000:]) + '\n'); log.flush()

# 打包 jpg 回传
back = os.path.join(os.getcwd(), '交回'); os.makedirs(back, exist_ok=True)
jpgs = sorted(glob.glob(os.path.join(a.out, '*.jpg')))
n, size, z = 0, 0, None
for j in jpgs:
    s = os.path.getsize(j)
    if z is None or size + s > 24 * 1024 * 1024:
        if z: z.close()
        n += 1; size = 0
        z = zipfile.ZipFile(os.path.join(back, f'材质样本_{n}.zip'), 'w', zipfile.ZIP_STORED)
    z.write(j, os.path.basename(j)); size += s
if z: z.close()
fails = [f'{m}_{e}_{v}' for m, e, v in jobs if not os.path.exists(os.path.join(a.out, f'{m}_{e}_{v}.png'))]
msg = f'共 {len(jobs)} 张，失败 {len(fails)} 张 {fails}，用时 {(time.time() - t_all) / 60:.0f} 分钟，打成 {n} 个包在 {back}'
print(msg); log.write(msg + '\n')
