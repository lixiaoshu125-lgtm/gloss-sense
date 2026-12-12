# 把渲好的材质样本拼成总览图：每种材质一行，四格 = 棚拍全景 / 棚拍特写 / 室内全景 / 室内特写。
# 用法：python make_sheet.py 图片目录 输出.jpg [每格宽]
import sys, os
from PIL import Image, ImageDraw, ImageFont

NAMES = {'brushed_al': '拉丝铝', 'anodized': '阳极氧化铝', 'chrome': '镜面金属', 'titanium': '钛', 'gunmetal': '枪灰喷砂',
         'copper': '铜', 'gold': '金', 'plastic_matte': '哑光塑料', 'plastic_gloss': '亮面塑料', 'frosted': '乳白半透明',
         'acrylic': '透明亚克力', 'silicone': '硅胶', 'glass': '透明玻璃', 'glass_frosted': '磨砂玻璃', 'lens_coated': '镀膜玻璃',
         'carbon': '碳纤维', 'ceramic': '白陶瓷', 'carpaint': '闪片车漆', 'leather': '皮革', 'fabric': '织物',
         'pcb_green': '绿油电路板', 'pcb_black': '哑黑电路板', 'wafer': '硅晶圆', 'cpu': 'CPU 顶盖', 'fpc': '柔性电路板'}
src, out = sys.argv[1], sys.argv[2]
cw = int(sys.argv[3]) if len(sys.argv) > 3 else 400
ch = cw * 9 // 16; lw = 150
cols = [('studio', 'wide'), ('studio', 'macro'), ('interior', 'wide'), ('interior', 'macro')]
mats = [m for m in NAMES if any(os.path.exists(os.path.join(src, f'{m}_{e}_{v}.{x}')) for e, v in cols for x in ('jpg', 'png'))]
f = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 22); fs = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
sheet = Image.new('RGB', (lw + 4 * (cw + 6), 34 + len(mats) * (ch + 6)), 'white'); d = ImageDraw.Draw(sheet)
for c, t in enumerate(['棚拍 · 全景', '棚拍 · 特写', '室内 · 全景', '室内 · 特写']):
    d.text((lw + c * (cw + 6) + 6, 6), t, fill='black', font=fs)
for r, m in enumerate(mats):
    y = 34 + r * (ch + 6)
    d.text((8, y + ch // 2 - 14), NAMES[m], fill='black', font=f)
    for c, (e, v) in enumerate(cols):
        p = next((os.path.join(src, f'{m}_{e}_{v}.{x}') for x in ('jpg', 'png') if os.path.exists(os.path.join(src, f'{m}_{e}_{v}.{x}'))), None)
        if p:
            sheet.paste(Image.open(p).convert('RGB').resize((cw, ch)), (lw + c * (cw + 6), y))
sheet.save(out, quality=90); print(out, sheet.size)
