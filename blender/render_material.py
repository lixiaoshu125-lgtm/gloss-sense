# 用 Blender Cycles 渲染材质样本（光线追踪）。场景和网页里的控制器 + 球一致（PCB 用自己的电路板场景）。
# 用法：blender -b -P render_material.py -- 材质 光 机位 输出.png [采样数] [宽]
#   材质：见 MATS（python run_all.py --list 可列出）
#   光：studio（棚拍：Blender 自带 studio 环境 + 两侧竖条柔光 + 头顶黑旗）/ interior（室内：自带 interior 环境 + 窗边主光）
#   机位：wide（全景，和网页同机位）/ macro（特写，浅景深，看纹理）
# 同时写一份同名 .jpg（质量 92），方便回传。有显卡就自动用（OPTIX > CUDA > HIP > ONEAPI），没有用 CPU。
# 环境贴图用 Blender 安装包自带的 CC0 HDRI（Poly Haven），不用联网下载。
import bpy, bmesh, sys, math, os
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:]
MAT, ENV, VIEW, OUT = argv[0], argv[1], argv[2], argv[3]
SAMPLES = int(argv[4]) if len(argv) > 4 else 256
W = int(argv[5]) if len(argv) > 5 else 1600

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


# ---------- 节点小工具 ----------
def new_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    return m, m.node_tree.nodes['Principled BSDF'], m.node_tree.nodes, m.node_tree.links


def setp(b, **kw):
    names = {'base': 'Base Color', 'metal': 'Metallic', 'rough': 'Roughness', 'ior': 'IOR', 'trans': 'Transmission Weight',
             'coat': 'Coat Weight', 'coat_rough': 'Coat Roughness', 'sheen': 'Sheen Weight', 'sheen_rough': 'Sheen Roughness',
             'sss': 'Subsurface Weight', 'sss_radius': 'Subsurface Radius', 'aniso': 'Anisotropic', 'spec': 'Specular IOR Level',
             'film': 'Thin Film Thickness', 'film_ior': 'Thin Film IOR', 'emit_color': 'Emission Color', 'emit': 'Emission Strength'}
    for k, v in kw.items():
        if isinstance(v, tuple) and len(v) == 3 and k in ('base', 'emit_color'):
            v = (*v, 1)
        b.inputs[names[k]].default_value = v


def obj_coords(N, L, scale=(1, 1, 1), rot=(0, 0, 0)):
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = scale; mp.inputs['Rotation'].default_value = rot
    L.new(tc.outputs['Object'], mp.inputs['Vector'])
    return mp.outputs['Vector']


def bump_from(N, L, b, height, strength, dist=0.002):
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = strength; bp.inputs['Distance'].default_value = dist
    L.new(height, bp.inputs['Height']); L.new(bp.outputs['Normal'], b.inputs['Normal'])
    return bp


def rough_range(N, L, b, fac, lo, hi, from_lo=0.0, from_hi=1.0):
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = from_lo; mr.inputs['From Max'].default_value = from_hi
    mr.inputs['To Min'].default_value = lo; mr.inputs['To Max'].default_value = hi
    L.new(fac, mr.inputs['Value']); L.new(mr.outputs['Result'], b.inputs['Roughness'])


def noise(N, L, vec, scale, detail=6, rough=0.6):
    nz = N.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = detail; nz.inputs['Roughness'].default_value = rough
    L.new(vec, nz.inputs['Vector']); return nz


# 拉丝纹：(沿纹路的拉伸, 横向密度, 凹凸强度)；环境变量 GRAIN="1.5,80,1.0" 可以试别的值
LEATHER = float(os.environ.get('LEATHER', '70'))  # 荔枝纹颗粒密度
GRAIN = tuple(float(x) for x in os.environ.get('GRAIN', '1.2,70,1.0').split(','))


def weave_image(n=512, threads=8):
    """平纹织物的高度图（经纬线一上一下交织，线上有细纤维），贴图用盒状投影贴到物体上，球面也不会出环。"""
    import numpy as np
    rng = np.random.default_rng(1)
    x = np.arange(n) / n * threads
    X, Y = np.meshgrid(x, x)
    fx, fy, ix, iy = X % 1, Y % 1, np.floor(X).astype(int), np.floor(Y).astype(int)
    up = (ix + iy) % 2 == 0
    warp = np.sin(np.pi * fx) ** 0.6 * (0.55 + 0.45 * np.sin(np.pi * fy))
    weft = np.sin(np.pi * fy) ** 0.6 * (0.55 + 0.45 * np.sin(np.pi * fx))
    h = np.where(up, warp, weft)
    fib = rng.random((n, n))
    fibx = sum(np.roll(fib, k, axis=0) for k in range(8)) / 8  # 沿经线方向拉长的纤维
    fiby = sum(np.roll(fib, k, axis=1) for k in range(8)) / 8
    h = h * 0.85 + 0.15 * np.where(up, fibx, fiby)
    h = (h - h.min()) / (h.max() - h.min())
    img = bpy.data.images.new('weave', n, n, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'  # 要在写像素之前设，之后设会把像素清掉
    rgba = np.stack([h, h, h, np.ones_like(h)], -1).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel()); img.pack()  # 打包，不然渲染时按「生成的空白图」处理
    return img


# ---------- 材质配方（中文名给网页用） ----------
def m_brushed(base=(0.91, 0.92, 0.93), rough=0.22, aniso=0.9, name='body'):
    """拉丝：沿 x 方向的细长划痕（拉长的噪波做凹凸和粗糙度起伏）+ 各向异性高光（被拉长成一条）。"""
    m, b, N, L = new_mat(name); setp(b, base=base, metal=1.0, aniso=aniso)
    v = obj_coords(N, L, scale=(GRAIN[0], GRAIN[1], GRAIN[1]))
    nz = noise(N, L, v, 1.0, detail=12, rough=0.75)
    bump_from(N, L, b, nz.outputs['Fac'], GRAIN[2], 0.003)
    rough_range(N, L, b, nz.outputs['Fac'], rough - 0.12, rough + 0.12, 0.3, 0.7)
    cx = N.new('ShaderNodeCombineXYZ'); cx.inputs['X'].default_value = 1.0
    vt = N.new('ShaderNodeVectorTransform'); vt.vector_type = 'VECTOR'; vt.convert_from = 'OBJECT'; vt.convert_to = 'WORLD'
    L.new(cx.outputs['Vector'], vt.inputs['Vector']); L.new(vt.outputs['Vector'], b.inputs['Tangent'])
    return m


def m_polished(base, rough, smudge=True, name='body'):
    """抛光金属：底子很光，叠一层若有若无的指纹 / 擦痕（粗糙度在 rough 上下浮动），真东西没有绝对干净的。"""
    m, b, N, L = new_mat(name); setp(b, base=base, metal=1.0, rough=rough)
    if smudge:
        nz = noise(N, L, obj_coords(N, L), 5.0, detail=4)
        rough_range(N, L, b, nz.outputs['Fac'], rough, rough + 0.07, 0.45, 0.8)
    return m


def m_blasted(base, rough=0.38, name='body'):
    """喷砂 / 阳极氧化：细密均匀的小颗粒，高光变成一片柔和的亮。"""
    m, b, N, L = new_mat(name); setp(b, base=base, metal=1.0, rough=rough)
    nz = noise(N, L, obj_coords(N, L), 900.0, detail=2)
    bump_from(N, L, b, nz.outputs['Fac'], 0.15, 0.001)
    return m


def m_plastic(base, rough, coat=0.0, name='body'):
    m, b, N, L = new_mat(name); setp(b, base=base, metal=0.0, rough=rough, coat=coat, coat_rough=0.03)
    if rough > 0.3:   # 哑光塑料有很细的皮纹
        nz = noise(N, L, obj_coords(N, L), 400.0, detail=3)
        bump_from(N, L, b, nz.outputs['Fac'], 0.12, 0.001)
    return m


def m_glass(rough=0.0, tint=(1, 1, 1), ior=1.5, film=0.0, absorb=None, name='body'):
    m, b, N, L = new_mat(name); setp(b, base=tint, metal=0.0, rough=rough, ior=ior, trans=1.0)
    if film:
        setp(b, film=film, film_ior=2.0)
    if absorb:  # 玻璃里的铁让厚的地方泛绿：越厚越绿（亚克力没有）
        va = N.new('ShaderNodeVolumeAbsorption'); va.inputs['Color'].default_value = (*absorb[0], 1); va.inputs['Density'].default_value = absorb[1]
        L.new(va.outputs[0], N['Material Output'].inputs['Volume'])
    return m


def m_milky(base=(0.92, 0.92, 0.9), rough=0.42):
    """乳白半透明塑料（灯罩、加湿器壳）：不透明到看不见后面，光钻进去再散出来，边和薄处更亮。"""
    m, b, N, L = new_mat('body'); setp(b, base=base, rough=rough, sss=1.0, sss_radius=(0.6, 0.6, 0.55))
    b.inputs['Subsurface Scale'].default_value = 0.25
    return m


def m_silicone(base=(0.3, 0.72, 0.62)):
    m, b, N, L = new_mat('body'); setp(b, base=base, rough=0.45, sss=1.0, sss_radius=(0.3, 0.4, 0.5))
    b.inputs['Subsurface Scale'].default_value = 0.15
    return m


def m_carbon():
    """碳纤维：斜纹编织（两组交错的条纹，用棋盘格决定哪一组在上）+ 厚清漆。"""
    m, b, N, L = new_mat('body'); setp(b, metal=0.0, rough=0.35, coat=1.0, coat_rough=0.02, aniso=0.6)
    v = obj_coords(N, L, scale=(7, 7, 7), rot=(0, 0, math.radians(45)))
    ck = N.new('ShaderNodeTexChecker'); ck.inputs['Scale'].default_value = 1.0
    L.new(v, ck.inputs['Vector'])
    wa = N.new('ShaderNodeTexWave'); wa.bands_direction = 'X'; wa.inputs['Scale'].default_value = 2.0; L.new(v, wa.inputs['Vector'])
    wb = N.new('ShaderNodeTexWave'); wb.bands_direction = 'Y'; wb.inputs['Scale'].default_value = 2.0; L.new(v, wb.inputs['Vector'])
    mx = N.new('ShaderNodeMix'); mx.data_type = 'FLOAT'
    L.new(ck.outputs['Fac'], mx.inputs['Factor']); L.new(wa.outputs['Fac'], mx.inputs['A']); L.new(wb.outputs['Fac'], mx.inputs['B'])
    cr = N.new('ShaderNodeValToRGB'); cr.color_ramp.elements[0].color = (0.006, 0.006, 0.007, 1); cr.color_ramp.elements[1].color = (0.05, 0.05, 0.055, 1)
    L.new(mx.outputs['Result'], cr.inputs['Fac']); L.new(cr.outputs['Color'], b.inputs['Base Color'])
    bump_from(N, L, b, mx.outputs['Result'], 0.25, 0.002)
    return m


def m_leather():
    """皮革（第四版，照高档皮具微距照）：细的网状皮纹——一块块微微鼓起的不规则小皮块，中间是窄而浅的折痕，
    大小两层网叠在一起才不像蛇皮；颜色几乎不花，只有折痕略深；光泽是缎面那种柔光，皮纹主要在高光里看得出来。
    之前是一颗颗圆粒 + 颜色斑点，远看像撒了芝麻 / 晒干的泥。"""
    m, b, N, L = new_mat('body'); setp(b, rough=0.45, coat=0.12, coat_rough=0.3, sheen=0.08, sheen_rough=0.4)
    v0 = obj_coords(N, L)
    wn_ = noise(N, L, v0, 6.0, detail=2)                      # 坐标轻轻扭一下，皮块不规整
    sub = N.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'; L.new(wn_.outputs['Color'], sub.inputs[0]); sub.inputs[1].default_value = (0.5, 0.5, 0.5)
    sca = N.new('ShaderNodeVectorMath'); sca.operation = 'SCALE'; L.new(sub.outputs['Vector'], sca.inputs[0]); sca.inputs['Scale'].default_value = 0.012
    add = N.new('ShaderNodeVectorMath'); add.operation = 'ADD'; L.new(v0, add.inputs[0]); L.new(sca.outputs['Vector'], add.inputs[1])
    v = add.outputs['Vector']

    def edge(scale, lo, hi):
        ve = N.new('ShaderNodeTexVoronoi'); ve.feature = 'DISTANCE_TO_EDGE'; ve.inputs['Scale'].default_value = scale; L.new(v, ve.inputs['Vector'])
        mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'
        mr.inputs['From Min'].default_value = 0.0; mr.inputs['From Max'].default_value = hi
        mr.inputs['To Min'].default_value = lo; mr.inputs['To Max'].default_value = 1.0
        L.new(ve.outputs['Distance'], mr.inputs['Value']); return mr.outputs['Result']
    c1 = edge(LEATHER, 0.0, 0.16)            # 大网：主折痕
    c2 = edge(LEATHER * 2.7, 0.8, 0.1)     # 小网：皮块上更浅的细纹
    vo = N.new('ShaderNodeTexVoronoi'); vo.feature = 'SMOOTH_F1'; vo.inputs['Scale'].default_value = LEATHER; L.new(v, vo.inputs['Vector'])
    dome = N.new('ShaderNodeMapRange'); dome.inputs['From Max'].default_value = 0.7; dome.inputs['To Min'].default_value = 1.0; dome.inputs['To Max'].default_value = 0.75
    L.new(vo.outputs['Distance'], dome.inputs['Value'])
    h1 = N.new('ShaderNodeMath'); h1.operation = 'MULTIPLY'; L.new(c1, h1.inputs[0]); L.new(c2, h1.inputs[1])
    h = N.new('ShaderNodeMath'); h.operation = 'MULTIPLY'; L.new(h1.outputs['Value'], h.inputs[0]); L.new(dome.outputs['Result'], h.inputs[1])
    bump_from(N, L, b, h.outputs['Value'], 0.6, 0.004)
    col = N.new('ShaderNodeMix'); col.data_type = 'RGBA'
    col.inputs[6].default_value = (0.03, 0.01, 0.0035, 1); col.inputs[7].default_value = (0.05, 0.018, 0.006, 1)
    L.new(c1, col.inputs['Factor']); L.new(col.outputs[2], b.inputs['Base Color'])
    big = noise(N, L, v0, 2.5, detail=3)     # 大块的光泽起伏（常摸的地方亮一点）
    r = N.new('ShaderNodeMath'); r.operation = 'MULTIPLY_ADD'; r.inputs[1].default_value = 0.3; L.new(big.outputs['Fac'], r.inputs[0]); L.new(h.outputs['Value'], r.inputs[2])
    rough_range(N, L, b, r.outputs['Value'], 0.6, 0.36, 0.3, 1.25)
    return m


def m_fabric():
    """织物：平纹交织的高度图（盒状投影，球面不出环）做凹凸 + 线间缝隙压暗 + 轻微绒光。"""
    m, b, N, L = new_mat('body'); setp(b, rough=0.95, sheen=0.3, sheen_rough=0.5, spec=0.2)
    tx = N.new('ShaderNodeTexImage'); tx.image = weave_image(); tx.projection = 'BOX'; tx.projection_blend = 0.3
    tx.interpolation = 'Cubic'
    L.new(obj_coords(N, L, scale=(6, 6, 6)), tx.inputs['Vector'])
    mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    mix.inputs[6].default_value = (0.015, 0.025, 0.07, 1); mix.inputs[7].default_value = (0.07, 0.11, 0.26, 1)
    L.new(tx.outputs['Color'], mix.inputs['Factor']); L.new(mix.outputs[2], b.inputs['Base Color'])
    bump_from(N, L, b, tx.outputs['Color'], 1.0, 0.006)
    return m


def m_carpaint():
    """车漆：底漆里有金属闪片（细小的随机法线），上面一层很光的清漆。"""
    m, b, N, L = new_mat('body'); setp(b, base=(0.45, 0.015, 0.02), metal=0.55, rough=0.35, coat=1.0, coat_rough=0.015)
    vo = N.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 350
    L.new(obj_coords(N, L), vo.inputs['Vector'])
    nm = N.new('ShaderNodeVectorMath'); nm.operation = 'SUBTRACT'; nm.inputs[1].default_value = (0.5, 0.5, 0.5)
    L.new(vo.outputs['Color'], nm.inputs[0])
    sc_ = N.new('ShaderNodeVectorMath'); sc_.operation = 'SCALE'; sc_.inputs['Scale'].default_value = 0.7
    L.new(nm.outputs['Vector'], sc_.inputs[0])
    geo = N.new('ShaderNodeNewGeometry')
    ad = N.new('ShaderNodeVectorMath'); ad.operation = 'ADD'
    L.new(geo.outputs['Normal'], ad.inputs[0]); L.new(sc_.outputs['Vector'], ad.inputs[1])
    nn = N.new('ShaderNodeVectorMath'); nn.operation = 'NORMALIZE'; L.new(ad.outputs['Vector'], nn.inputs[0])
    L.new(nn.outputs['Vector'], b.inputs['Normal'])
    return m


def m_ceramic():
    m, b, N, L = new_mat('body'); setp(b, base=(0.9, 0.86, 0.78), rough=0.4, coat=1.0, coat_rough=0.06, sss=0.3)
    return m


MATS = {  # 键: (中文名, 分组, 做法)
    'brushed_al':   ('拉丝铝', '金属', lambda: m_brushed()),
    'anodized':     ('阳极氧化铝（蓝）', '金属', lambda: m_blasted((0.08, 0.2, 0.55), 0.38)),
    'chrome':       ('镜面金属 / 镀铬', '金属', lambda: m_polished((0.95, 0.95, 0.96), 0.03)),
    'titanium':     ('钛（细拉丝）', '金属', lambda: m_brushed((0.36, 0.32, 0.28), 0.3, 0.5)),
    'gunmetal':     ('枪灰色喷砂金属', '金属', lambda: m_blasted((0.18, 0.19, 0.2), 0.32)),
    'copper':       ('铜', '金属', lambda: m_polished((0.96, 0.55, 0.36), 0.14)),
    'gold':         ('金', '金属', lambda: m_polished((1.0, 0.77, 0.34), 0.1)),
    'plastic_matte': ('哑光塑料', '塑料橡胶', lambda: m_plastic((0.045, 0.045, 0.047), 0.6)),
    'plastic_gloss': ('亮面白塑料', '塑料橡胶', lambda: m_plastic((0.8, 0.82, 0.85), 0.08, coat=0.8)),
    'frosted':      ('乳白半透明塑料', '塑料橡胶', lambda: m_milky()),
    'acrylic':      ('透明亚克力', '塑料橡胶', lambda: m_glass(0.0, (0.97, 0.99, 1.0), 1.49)),
    'silicone':     ('硅胶', '塑料橡胶', lambda: m_silicone()),
    'glass':        ('透明玻璃', '玻璃', lambda: m_glass(0.0, (0.97, 1.0, 0.98), 1.52, absorb=((0.55, 0.85, 0.7), 0.5))),
    'glass_frosted': ('磨砂玻璃', '玻璃', lambda: m_glass(0.3, (0.96, 0.98, 0.98), 1.52)),
    'lens_coated':  ('镀膜镜头玻璃', '玻璃', lambda: m_glass(0.0, (0.97, 0.98, 1.0), 1.6, film=450)),
    'carbon':       ('碳纤维', '硬件', lambda: m_carbon()),
    # 电子硬件：每种是自己的场景（见下面 SCENES）
    'pcb_green':    ('绿油电路板 + 沉金', '电子硬件', None),
    'pcb_black':    ('哑黑电路板 + 镀锡 + 屏蔽罩', '电子硬件', None),
    'wafer':        ('硅晶圆', '电子硬件', None),
    'cpu':          ('CPU 金属顶盖', '电子硬件', None),
    'fpc':          ('柔性电路板（琥珀色）', '电子硬件', None),
    'ceramic':      ('白陶瓷', '硬件', lambda: m_ceramic()),
    'carpaint':     ('金属闪片车漆', '其他', lambda: m_carpaint()),
    'leather':      ('皮革', '其他', lambda: m_leather()),
    'fabric':       ('织物', '其他', lambda: m_fabric()),
    # 下面两种只给「光」那几组对照用，不进材质库
    'satin_grey':   ('缎面灰塑料', '光', lambda: m_plastic((0.16, 0.17, 0.18), 0.42)),
    'gloss_dark':   ('黑色亮面塑料', '光', lambda: m_plastic((0.02, 0.02, 0.022), 0.05, coat=1.0)),
}
if MAT not in MATS:
    raise SystemExit('unknown material ' + MAT)


def simple(name, base, rough, metal=0.0, coat=0.0):
    m, b, N, L = new_mat(name); setp(b, base=base, rough=rough, metal=metal, coat=coat, coat_rough=0.05)
    return m


rubber = simple('rubber', (0.02, 0.02, 0.022), 0.8)
screen, sb, _, _ = new_mat('screen')
setp(sb, base=(0.005, 0.01, 0.02), rough=0.04, emit_color=(0.08, 0.25, 0.5), emit=0.25)
floor_m = simple('floor', (0.42, 0.40, 0.37), 0.9)


def obj_add(o, mat, smooth=True):
    o.data.materials.append(mat)
    if smooth:
        bpy.ops.object.shade_smooth()
    return o


def box(loc, size, mat, bevel=0.0, seg=4):
    bpy.ops.mesh.primitive_cube_add(location=loc); o = bpy.context.object
    o.scale = tuple(s / 2 for s in size); bpy.ops.object.transform_apply(scale=True)
    if bevel:
        bv = o.modifiers.new('bevel', 'BEVEL'); bv.width = bevel; bv.segments = seg; bv.limit_method = 'NONE'
    return obj_add(o, mat, smooth=bool(bevel))


# ---------- 物体 ----------
def ellipsoid(loc, size, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=loc, segments=12, ring_count=6); o = bpy.context.object
    o.scale = size; o.rotation_euler = rot
    return obj_add(o, mat)


def seg(p0, p1, w, h, mat, z):
    """两点之间一条扁的走线（盒子），用来画电路板走线。"""
    p0, p1 = Vector((*p0, z)), Vector((*p1, z)); d = p1 - p0
    bpy.ops.mesh.primitive_cube_add(location=(p0 + p1) / 2); o = bpy.context.object
    o.scale = (d.length / 2 + w / 2, w / 2, h / 2); o.rotation_euler = (0, 0, math.atan2(d.y, d.x))
    return obj_add(o, mat, smooth=False)


def scene_controller(body):
    # 控制器（和网页同尺寸；Blender z 朝上，网页的 -z 对应这里的 +y）+ 球
    box((0, 0, 0.25), (2.2, 1.25, 0.5), body, bevel=0.2, seg=10)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.29, depth=0.08, location=(-0.5, 0, 0.54), vertices=64); obj_add(bpy.context.object, rubber)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.065, depth=0.38, location=(-0.5, 0, 0.72), vertices=32); obj_add(bpy.context.object, rubber)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.19, location=(-0.5, 0, 0.95), segments=64, ring_count=32); obj_add(bpy.context.object, body)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0.48, 0.12, 0.503)); sp = bpy.context.object; sp.scale = (0.75, 0.48, 1); obj_add(sp, screen, False)
    for i in range(4):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.04, location=(0.25 + i * 0.16, -0.35, 0.52), vertices=32); obj_add(bpy.context.object, rubber)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(2.05, -0.15, 0.6), segments=128, ring_count=64); obj_add(bpy.context.object, body)
    if MAT == 'leather':   # 皮具一眼认得出的是缝线：顶面一圈米色明线
        thread = simple('thread', (0.55, 0.45, 0.3), 0.8)
        X, Y, step = 0.9, 0.43, 0.055
        pts = []
        for (a, b2) in [((-X, -Y), (X, -Y)), ((X, -Y), (X, Y)), ((X, Y), (-X, Y)), ((-X, Y), (-X, -Y))]:
            n = int(Vector((b2[0] - a[0], b2[1] - a[1], 0)).length / step)
            for k in range(n):
                t = (k + 0.5) / n; pts.append(((a[0] + (b2[0] - a[0]) * t, a[1] + (b2[1] - a[1]) * t), math.atan2(b2[1] - a[1], b2[0] - a[0])))
        for (x, y), ang in pts:
            ellipsoid((x, y, 0.5), (0.018, 0.0055, 0.005), thread, (0, 0, ang))
    return Vector((0.7, 0, 0.45)), Vector((1.35, -0.2, 0.55)), Vector((0.7, -4.94, 2.98)), Vector((0.55, -2.35, 1.25))


def m_epoxy(name='epoxy'):
    """芯片塑封料：很细的磨砂颗粒，哑，高光是一片柔的灰。"""
    m, b, N, L = new_mat(name); setp(b, base=(0.012, 0.012, 0.014), rough=0.72, spec=0.35)
    nz = noise(N, L, obj_coords(N, L), 1500.0, detail=2)
    bump_from(N, L, b, nz.outputs['Fac'], 0.25, 0.0005)
    return m


def m_mask(base, rough, coat, name='mask'):
    """阻焊油墨：底下是板，表面一层树脂，亮面的会有一点点橘皮纹，高光边缘不是死平的。"""
    m, b, N, L = new_mat(name); setp(b, base=base, rough=rough, coat=coat, coat_rough=0.04 if coat > 0.5 else 0.3)
    nz = noise(N, L, obj_coords(N, L), 60.0, detail=3)
    bump_from(N, L, b, nz.outputs['Fac'], 0.04, 0.002)
    return m


def text(body, loc, size, mat, rot=0.0):
    bpy.ops.object.text_add(location=loc); t = bpy.context.object
    t.data.body = body; t.data.size = size; t.data.align_x = 'CENTER'; t.data.align_y = 'CENTER'
    t.rotation_euler = (0, 0, rot); t.data.materials.append(mat)
    return t


def scene_board(kind):
    """电路板（第四版，照高端电子产品广告的样子）：比例改成真的——一颗 80 脚的方形芯片（细间距引脚 + 激光刻字），
    周围上百颗 0402 / 0603 小电阻电容、几颗小芯片、晶振、排针座、镀金安装孔，走线细而密，从芯片引脚扇出。
    green = 偏青的亮面绿油 + 沉金；black = 哑黑阻焊 + 镀锡 + 屏蔽罩。之前件太少太大、像积木。"""
    import random
    R = random.Random(7)
    if kind == 'green':
        mask = m_mask((0.006, 0.075, 0.05), 0.22, 1.0); trace = m_mask((0.012, 0.11, 0.075), 0.22, 1.0, name='trace')
        pad = m_polished((1.0, 0.77, 0.34), 0.22, name='enig'); silk_c = (0.85, 0.86, 0.84)
    else:
        mask = m_mask((0.01, 0.01, 0.012), 0.5, 0.0); trace = m_mask((0.022, 0.022, 0.026), 0.45, 0.0, name='trace')
        pad = m_blasted((0.82, 0.82, 0.82), 0.22, name='tin'); silk_c = (0.75, 0.75, 0.72)
    silk = simple('silk', silk_c, 0.75)
    tin = m_polished((0.85, 0.85, 0.86), 0.2, name='solder')
    epoxy = m_epoxy(); mark = simple('mark', (0.09, 0.09, 0.1), 0.75)
    res_b = simple('res', (0.012, 0.012, 0.013), 0.45); cap_b = simple('cap', (0.42, 0.31, 0.19), 0.45)
    gold = m_polished((1.0, 0.77, 0.34), 0.2, name='gold'); hole = simple('hole', (0.0, 0.0, 0.0), 1.0)
    Z = 0.08
    box((0, 0, Z / 2), (3.4, 2.2, Z), mask, bevel=0.008, seg=2)
    keep = []   # 已经占了的地方，小电阻电容别放进去

    def occupy(x0, y0, x1, y1):
        keep.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))

    def free(x, y, m=0.06):
        return all(not (a - m < x < c + m and b_ - m < y < d + m) for a, b_, c, d in keep)
    # 主芯片：QFP 80 脚（每边 20 脚，间距 0.034），塑封体 + 激光刻字 + 1 脚圆点
    cx, cy, S = 0.15, 0.15, 0.78
    box((cx, cy, Z + 0.045), (S, S, 0.07), epoxy, bevel=0.006, seg=2)
    text('GX7 4182\nA1K93 TW', (cx, cy + 0.02, Z + 0.0805), 0.085, mark)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.025, depth=0.002, location=(cx - S / 2 + 0.07, cy - S / 2 + 0.07, Z + 0.0805), vertices=24)
    obj_add(bpy.context.object, simple('dot', (0.05, 0.05, 0.055), 0.3))
    occupy(cx - S / 2 - 0.12, cy - S / 2 - 0.12, cx + S / 2 + 0.12, cy + S / 2 + 0.12)
    pins = [cx - 0.323 + i * 0.034 for i in range(20)]
    for p in pins:
        for (x, y, sx, sy) in [(p, cy - S / 2 - 0.035, 0.014, 0.07), (p, cy + S / 2 + 0.035, 0.014, 0.07)]:
            box((x, y, Z + 0.012), (sx, sy, 0.012), tin); box((x, y, Z + 0.002), (sx + 0.008, sy + 0.01, 0.004), pad)
        q = p - cx + cy
        for (x, y, sx, sy) in [(cx - S / 2 - 0.035, q, 0.07, 0.014), (cx + S / 2 + 0.035, q, 0.07, 0.014)]:
            box((x, y, Z + 0.012), (sx, sy, 0.012), tin); box((x, y, Z + 0.002), (sx + 0.01, sy + 0.008, 0.004), pad)
    tw, hz = 0.013, [0.006, 0.0066, 0.0072]
    # 下边 20 脚扇出：先直下、再 45° 摊开、再直下到金手指（绿板）或过孔（黑板）
    y_edge = cy - S / 2 - 0.08
    for i, p in enumerate(pins):
        xf = 0.15 + (p - cx) * 2.25
        y1 = y_edge - 0.06; y2 = y1 - abs(xf - p)
        seg((p, y_edge), (p, y1), tw, hz[0], trace, Z + 0.001)
        seg((p, y1), (xf, y2), tw, hz[1], trace, Z + 0.001)
        seg((xf, y2), (xf, -0.9), tw, hz[2], trace, Z + 0.001)
        if kind == 'green':
            box((xf, -1.0, Z + 0.002), (0.05, 0.19, 0.004), gold)
        else:
            bpy.ops.mesh.primitive_cylinder_add(radius=0.022, depth=0.006, location=(xf, -0.92, Z + 0.003), vertices=16); obj_add(bpy.context.object, pad)
    occupy(-1.45, -1.1, 1.75, -0.28)
    # 左边 20 脚：往左摊开，走到左边一片过孔阵
    x_edge = cx - S / 2 - 0.08
    for i, p in enumerate(pins):
        q = p - cx + cy; yf = cy + (q - cy) * 1.8
        x1 = x_edge - 0.05; x2 = x1 - abs(yf - q)
        seg((x_edge, q), (x1, q), tw, hz[0], trace, Z + 0.001)
        seg((x1, q), (x2, yf), tw, hz[1], trace, Z + 0.001)
        seg((x2, yf), (-1.05, yf), tw, hz[2], trace, Z + 0.001)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=0.006, location=(-1.07 - 0.05 * (i % 2), yf, Z + 0.003), vertices=16); obj_add(bpy.context.object, pad)
    occupy(-1.15, cy - 0.65, x_edge, cy + 0.65)
    # 上边、右边：短短一截到旁边的过孔
    for i, p in enumerate(pins):
        q = p - cx + cy; off = 0.08 + 0.05 * (i % 3)
        seg((p, cy + S / 2 + 0.08), (p, cy + S / 2 + 0.08 + off), tw, hz[0], trace, Z + 0.001)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.018, depth=0.006, location=(p, cy + S / 2 + 0.1 + off, Z + 0.003), vertices=16); obj_add(bpy.context.object, pad)
        seg((cx + S / 2 + 0.08, q), (cx + S / 2 + 0.08 + off, q), tw, hz[0], trace, Z + 0.001)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.018, depth=0.006, location=(cx + S / 2 + 0.1 + off, q, Z + 0.003), vertices=16); obj_add(bpy.context.object, pad)
    occupy(cx - S / 2, cy + S / 2, cx + S / 2, cy + S / 2 + 0.3); occupy(cx + S / 2, cy - S / 2, cx + S / 2 + 0.3, cy + S / 2)
    # 板上别处成组的走线（总线），让空地不空
    bus = [((-1.55, 0.42), (-0.45, 0.42), 0, 6), ((0.72, -0.22), (0.72, 0.62), 1, 5), ((-1.5, -0.05), (-1.22, -0.05), 0, 4)]
    if kind == 'green':
        bus.append(((0.7, 0.3), (1.55, 0.3), 0, 4))
    for (a, b2, vert, n) in bus:
        for k in range(n):
            d = k * 0.04
            p0 = (a[0] + d, a[1]) if vert else (a[0], a[1] + d); p1 = (b2[0] + d, b2[1]) if vert else (b2[0], b2[1] + d)
            seg(p0, p1, 0.012, hz[k % 3], trace, Z + 0.001)
        occupy(a[0] - 0.02, a[1] - 0.02, (b2[0] + (n - 1) * 0.04 * vert) + 0.02, b2[1] + (n - 1) * 0.04 * (1 - vert) + 0.02)
    # 小芯片（SOIC-8 / QFN）
    for (x, y, rot, qfn) in [(1.2, 0.75, 0, False), (1.25, 0.1, 90, True), (-0.75, 0.85, 0, True), (0.95, -0.15, 0, False)]:
        o = box((x, y, Z + 0.025), (0.24 if not qfn else 0.2, 0.15 if not qfn else 0.2, 0.035), epoxy, bevel=0.004, seg=2)
        o.rotation_euler = (0, 0, math.radians(rot))
        if not qfn:
            for k in range(4):
                for sgn in (-1, 1):
                    box((x - 0.09 + k * 0.06, y + sgn * 0.1, Z + 0.01), (0.018, 0.06, 0.01), tin)
        else:
            for k in range(5):
                for sgn in (-1, 1):
                    box((x - 0.08 + k * 0.04, y + sgn * 0.105, Z + 0.004), (0.016, 0.02, 0.006), tin)
                    box((x + sgn * 0.105, y - 0.08 + k * 0.04, Z + 0.004), (0.02, 0.016, 0.006), tin)
        occupy(x - 0.17, y - 0.15, x + 0.17, y + 0.15)
    # 晶振（金属壳）+ 排针座
    box((-0.25, 0.9, Z + 0.03), (0.3, 0.13, 0.05), m_polished((0.88, 0.88, 0.88), 0.12, name='xtal'), bevel=0.01, seg=3)
    occupy(-0.42, 0.82, -0.08, 0.98)
    plastic = simple('conn', (0.02, 0.02, 0.022), 0.4)
    if kind == 'green':
        box((0.85, 1.0, Z + 0.07), (1.2, 0.16, 0.14), plastic, bevel=0.006, seg=2)
        for k in range(18):
            box((0.3 + k * 0.065, 1.0, Z + 0.141), (0.03, 0.08, 0.004), gold)
        occupy(0.2, 0.9, 1.5, 1.1)
    else:
        sh = m_blasted((0.82, 0.82, 0.8), 0.3, name='shield')
        o = box((1.15, 0.55, Z + 0.06), (0.8, 0.75, 0.1), sh, bevel=0.012, seg=3)
        for k in range(5):   # 屏蔽罩上的散热小孔
            for j in range(4):
                bpy.ops.mesh.primitive_cylinder_add(radius=0.022, depth=0.004, location=(0.88 + k * 0.13, 0.36 + j * 0.13, Z + 0.111), vertices=16); obj_add(bpy.context.object, hole)
        occupy(0.7, 0.12, 1.6, 0.98)
    # 安装孔：镀金圆环 + 黑孔
    for (x, y) in [(-1.55, 0.95), (1.55, 0.95), (-1.55, -0.95), (1.55, -0.95)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.09, depth=0.004, location=(x, y, Z + 0.002), vertices=48); obj_add(bpy.context.object, pad)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=0.006, location=(x, y, Z + 0.003), vertices=32); obj_add(bpy.context.object, hole)
        occupy(x - 0.1, y - 0.1, x + 0.1, y + 0.1)
    # 上百颗小电阻电容：随机撒在空地上，0402 / 0603 两种，横竖都有，旁边印白色编号
    n_r = n_c = 0; labels = 0
    for gx in range(-20, 21):
        for gy in range(-13, 14):
            x, y = gx * 0.08 + R.uniform(-0.015, 0.015), gy * 0.08 + R.uniform(-0.015, 0.015)
            if abs(x) > 1.6 or abs(y) > 1.0 or not free(x, y, 0.035) or R.random() > 0.85:
                continue
            big = R.random() < 0.4; Lc, Wc, Hc = (0.09, 0.045, 0.03) if big else (0.06, 0.03, 0.022)
            is_cap = R.random() < 0.5; vert = R.random() < 0.5
            sx, sy = (Wc, Lc) if vert else (Lc, Wc)
            box((x, y, Z + Hc / 2 + 0.002), (sx * 0.62 if not vert else sx, sy if not vert else sy * 0.62, Hc), cap_b if is_cap else res_b)
            e = Lc / 2 - Lc * 0.1
            for sgn in (-1, 1):
                ex, ey = (0, sgn * e) if vert else (sgn * e, 0)
                box((x + ex, y + ey, Z + Hc / 2 + 0.002), (Wc if vert else Lc * 0.2, Lc * 0.2 if vert else Wc, Hc + 0.002), tin)
                box((x + ex * 1.15, y + ey * 1.15, Z + 0.002), (Wc * 1.2 if vert else Lc * 0.3, Lc * 0.3 if vert else Wc * 1.2, 0.004), pad)
            occupy(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2)
            if is_cap:
                n_c += 1
            else:
                n_r += 1
            if labels < 30 and R.random() < 0.5:
                lx, ly = (x + 0.06, y) if vert else (x, y + 0.055)
                if free(lx, ly, 0.0):
                    text(('C' if is_cap else 'R') + str(n_c if is_cap else n_r), (lx, ly, Z + 0.0005), 0.035, silk, math.radians(90) if vert else 0)
                    labels += 1
    text('U1', (cx - S / 2 - 0.02, cy + S / 2 + 0.05, Z + 0.0005), 0.05, silk)
    for (p0, p1) in [((cx - S / 2 - 0.11, cy - S / 2 - 0.11), (cx - S / 2 + 0.05, cy - S / 2 - 0.11)),
                     ((cx - S / 2 - 0.11, cy - S / 2 - 0.11), (cx - S / 2 - 0.11, cy - S / 2 + 0.05))]:   # 1 脚角标
        seg(p0, p1, 0.012, 0.002, silk, Z + 0.001)
    return Vector((0, -0.1, 0.05)), Vector((cx - 0.15, cy - 0.3, 0.1)), Vector((0.4, -4.0, 2.9)), Vector((-0.55, -1.45, 0.55))


def scene_wafer():
    """硅晶圆：镜面一样亮的硅片，上面一格格芯片；每格电路层薄膜厚薄不同，干涉出不同颜色（彩虹感），格子之间的切割道更哑。"""
    m, b, N, L = new_mat('wafer'); setp(b, base=(0.45, 0.47, 0.52), metal=1.0, rough=0.04)
    v = obj_coords(N, L)
    br = N.new('ShaderNodeTexBrick'); br.offset = 0.0; br.squash = 1.0     # 芯片格子（每格约 6.5 mm）
    br.inputs['Scale'].default_value = 1.0; br.inputs['Brick Width'].default_value = 0.065; br.inputs['Row Height'].default_value = 0.065
    br.inputs['Mortar Size'].default_value = 0.003; br.inputs['Bias'].default_value = 0.0
    br.inputs['Color1'].default_value = (0, 0, 0, 1); br.inputs['Color2'].default_value = (1, 1, 1, 1); L.new(v, br.inputs['Vector'])
    bi = N.new('ShaderNodeTexBrick'); bi.offset = 0.5                          # 格子里面的电路块
    bi.inputs['Scale'].default_value = 1.0; bi.inputs['Brick Width'].default_value = 0.016; bi.inputs['Row Height'].default_value = 0.011
    bi.inputs['Mortar Size'].default_value = 0.0015; L.new(v, bi.inputs['Vector'])
    bw = N.new('ShaderNodeRGBToBW'); L.new(br.outputs['Color'], bw.inputs['Color'])
    nz = noise(N, L, v, 0.6, detail=2, rough=0.4)                               # 整片薄膜厚度缓慢变化 + 每格一点点差别
    f1 = N.new('ShaderNodeMath'); f1.operation = 'MULTIPLY_ADD'; f1.inputs[1].default_value = 160; f1.inputs[2].default_value = 340
    L.new(nz.outputs['Fac'], f1.inputs[0])
    f2 = N.new('ShaderNodeMath'); f2.operation = 'MULTIPLY_ADD'; f2.inputs[1].default_value = 25
    L.new(bw.outputs['Val'], f2.inputs[0]); L.new(f1.outputs['Value'], f2.inputs[2])
    mo = N.new('ShaderNodeMath'); mo.operation = 'MAXIMUM'; L.new(br.outputs['Fac'], mo.inputs[0]); L.new(bi.outputs['Fac'], mo.inputs[1])
    inv = N.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1.0; L.new(br.outputs['Fac'], inv.inputs[1])
    fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'; L.new(f2.outputs['Value'], fm.inputs[0]); L.new(inv.outputs['Value'], fm.inputs[1])
    L.new(fm.outputs['Value'], b.inputs['Thin Film Thickness']); b.inputs['Thin Film IOR'].default_value = 1.46
    rough_range(N, L, b, mo.outputs['Value'], 0.03, 0.25)
    bpy.ops.mesh.primitive_cylinder_add(radius=1.5, depth=0.02, location=(0, 0, 0.06), vertices=256); w = bpy.context.object
    obj_add(w, m, smooth=False)
    bpy.ops.mesh.primitive_cylinder_add(radius=1.2, depth=0.05, location=(0, 0, 0.025), vertices=128); obj_add(bpy.context.object, simple('stand', (0.02, 0.02, 0.02), 0.6))
    return Vector((0, 0.2, 0.06)), Vector((0.25, -0.35, 0.07)), Vector((0, -4.3, 2.6)), Vector((0.55, -1.75, 0.75))


def scene_cpu():
    """CPU：绿色基板 + 镀镍铜顶盖（细喷砂的哑银，边上倒角亮一点）+ 顶盖周围的小电容。"""
    sub = simple('substrate', (0.05, 0.16, 0.07), 0.35, coat=0.5)
    nickel = m_blasted((0.8, 0.8, 0.78), 0.34, name='nickel')
    gold = m_polished((1.0, 0.77, 0.34), 0.3, name='gold')
    cap = simple('cap', (0.3, 0.22, 0.13), 0.4)
    root = bpy.data.objects.new('cpu', None); sc.collection.objects.link(root)
    parts = [box((0, 0, 0.03), (1.8, 1.8, 0.06), sub, bevel=0.01, seg=2),
             box((0, 0.05, 0.115), (1.25, 1.35, 0.11), nickel, bevel=0.05, seg=6)]
    for i in range(10):
        x = -0.72 + i * 0.16
        parts.append(box((x, -0.8, 0.07), (0.07, 0.04, 0.025), cap)); parts.append(box((x, -0.8 + 0.03, 0.07), (0.02, 0.045, 0.028), gold))
    for p in parts:
        p.parent = root
    root.rotation_euler = (0, 0, math.radians(18))
    return Vector((0, 0, 0.08)), Vector((0.2, -0.15, 0.15)), Vector((0.3, -3.6, 2.6)), Vector((0.75, -1.45, 0.85))


def scene_fpc():
    """柔性电路板：琥珀色半透明的聚酰亚胺薄膜弯成 S 形，里面夹着铜走线，一头是金手指。"""
    kap, kb, _, _ = new_mat('kapton'); setp(kb, base=(0.78, 0.26, 0.02), rough=0.1, ior=1.7, trans=0.7)
    copper = m_polished((0.96, 0.55, 0.36), 0.2, name='copper')
    gold = m_polished((1.0, 0.77, 0.34), 0.25, name='gold')
    zf = lambda x: 0.03 + 0.55 / (1 + math.exp(-3.2 * x))

    def strip(y0, y1, mat, thick, dz=0.0, x0=-1.7, x1=1.7):
        me = bpy.data.meshes.new('s'); bm = bmesh.new(); n = 96
        rows = []
        for k in range(n + 1):
            x = x0 + (x1 - x0) * k / n
            rows.append([bm.verts.new((x, y0, zf(x) + dz)), bm.verts.new((x, y1, zf(x) + dz))])
        for k in range(n):
            bm.faces.new((rows[k][0], rows[k + 1][0], rows[k + 1][1], rows[k][1]))
        bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('s', me); sc.collection.objects.link(o)
        so = o.modifiers.new('t', 'SOLIDIFY'); so.thickness = thick; so.offset = 0
        o.data.materials.append(mat)
        for p in o.data.polygons:
            p.use_smooth = True
        return o
    strip(-0.42, 0.42, kap, 0.03)
    for i in range(7):
        y = -0.3 + i * 0.1
        strip(y - 0.022, y + 0.022, copper, 0.008, 0.0, -1.55, 1.7)
        strip(y - 0.03, y + 0.03, gold, 0.004, 0.017, -1.7, -1.35)
    return Vector((0, 0, 0.3)), Vector((-0.9, -0.1, 0.18)), Vector((0.2, -4.0, 2.4)), Vector((-0.15, -1.6, 0.85))


SCENES = {'pcb_green': lambda: scene_board('green'), 'pcb_black': lambda: scene_board('black'),
          'wafer': scene_wafer, 'cpu': scene_cpu, 'fpc': scene_fpc}
if MAT in SCENES:
    TARGET_WIDE, TARGET_MACRO, CAM_WIDE, CAM_MACRO = SCENES[MAT]()
else:
    TARGET_WIDE, TARGET_MACRO, CAM_WIDE, CAM_MACRO = scene_controller(MATS[MAT][2]())

# 无缝背景纸：地面往后弯上去成墙
me = bpy.data.meshes.new('sweep'); bm = bmesh.new()
prof = [(-15.0, 0.0), (3.0, 0.0)] + [(3 + 3 * math.sin(a), 3 - 3 * math.cos(a)) for a in [math.pi / 2 * k / 12 for k in range(1, 13)]] + [(6.0, 14.0)]
rows = [[bm.verts.new((x, y, z)) for (y, z) in prof] for x in (-15.0, 15.0)]
for i in range(len(prof) - 1):
    bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
bm.to_mesh(me); bm.free()
sweep = bpy.data.objects.new('sweep', me); sc.collection.objects.link(sweep); sweep.data.materials.append(floor_m)
for p in sweep.data.polygons:
    p.use_smooth = True

# ---------- 光 ----------
def kelvin_rgb(K):
    """色温 → 线性 RGB（Tanner Helland 近似，再转线性）。"""
    t = K / 100
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b_ = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(255, max(0, v)) / 255 for v in (r, g, b_)]
    return tuple(v ** 2.2 for v in c)


def sph(tgt, az, el, d):
    """绕目标的方位：az=0 是镜头这边（相机在 -y），-90 左边，90 右边，180 背后；el 是抬高角。"""
    a, e = math.radians(az), math.radians(el)
    return tgt + Vector((math.sin(a) * math.cos(e) * d, -math.cos(a) * math.cos(e) * d, math.sin(e) * d))


def area(loc, tgt, size, energy, K=5600, size_y=None):
    bpy.ops.object.light_add(type='AREA', location=loc); l = bpy.context.object
    l.data.size = size; l.data.energy = energy; l.data.color = kelvin_rgb(K)
    if size_y:
        l.data.shape = 'RECTANGLE'; l.data.size_y = size_y
    l.rotation_euler = (tgt - l.location).to_track_quat('-Z', 'Y').to_euler()
    return l


FILL_R = {2: 2.45, 4: 0.77, 16: 0.05}   # 量出来的：亮面 ≈ 暗面 × 2 / 4 / 16
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links
T = TARGET_WIDE
if ENV.startswith('pro_'):
    # 高端电子产品广告那种冷调棚拍：暗底（或冷白高调），背后上方一大片冷白柔光在亮面上拉出整片反光，两侧细长灯条勾边
    look = ENV[4:]
    bgc, bgs, flc = {'dark': ((0.02, 0.035, 0.06), 0.06, (0.003, 0.004, 0.006)),
                     'teal': ((0.01, 0.04, 0.05), 0.06, (0.002, 0.004, 0.005)),
                     'bright': ((0.75, 0.82, 0.9), 0.8, (0.45, 0.48, 0.52))}[look]
    wn['Background'].inputs['Color'].default_value = (*bgc, 1); wn['Background'].inputs['Strength'].default_value = bgs
    fb = floor_m.node_tree.nodes['Principled BSDF']; setp(fb, base=flc, rough=0.8, spec=0.0 if look != 'bright' else 0.5)
    km = {'wafer': 0.25, 'cpu': 0.55}.get(MAT, 1.0)   # 晶圆是镜面、顶盖很亮：主灯照原样会整块反成一片死白，压暗一些
    if look == 'bright':
        area(sph(T, 0, 80, 5), T, 6, 700 * km, 7500); area(sph(T, 175, 30, 5), T, 5, 600 * km, 8000, size_y=1.6)
        for az in (-100, 100):
            area(sph(T, az, 15, 4), T, 0.2, 200, 8000, size_y=2.5)
    else:
        kc, rc = ((None, None) if look == 'dark' else ((0.2, 0.65, 1.0), (0.03, 0.2, 1.0)))
        k = area(sph(T, 155, 30, 5), T, 3.0, 700 * km, 9000, size_y=1.0)
        f = area(sph(T, -35, 55, 5), T, 1.5, 120, 8000)
        rims = [area(sph(T, az, 12, 4), T, 0.15, 260, 12000, size_y=2.5) for az in (-100, 100)]
        if kc:
            k.data.color = kc; k.data.energy = 1300 * km; f.data.color = (0.3, 0.6, 1.0)
            for r_ in rims:
                r_.data.color = rc; r_.data.energy = 700
    key_color_neutral = True
elif ENV in ('studio', 'interior'):
    env = wn.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(os.path.join(os.path.dirname(bpy.app.binary_path), f'{bpy.app.version[0]}.{bpy.app.version[1]}',
                                                  'datafiles', 'studiolights', 'world', ENV + '.exr'))
    wl.new(env.outputs['Color'], wn['Background'].inputs['Color']); wn['Background'].inputs['Strength'].default_value = 1.0
    area(Vector((-4.0, -2.5, 4.5)), T, 4, 600, K=6500)
    key_color_neutral = True
else:
    # 「光」对照用的布光：环境是一片均匀的灰（= 补光，从四面八方来），主光是一盏面光源。
    # FILL 环境变量可以覆盖补光强度（量光比时用）
    P = {
        'L_hard':  dict(key=(-55, 40, 6, 0.12, 700), fill=0.12),
        'L_soft':  dict(key=(-55, 40, 6, 6.0, 700), fill=0.12),
        'L_front': dict(key=(8, 22, 6, 2.5, 600), fill=0.1),
        'L_side':  dict(key=(-90, 18, 6, 2.5, 650), fill=0.06),
        'L_back':  dict(key=(170, 15, 6, 2.5, 300), fill=0.05, rim=True),
        'L_top':   dict(key=(0, 88, 6, 2.5, 650), fill=0.06),
        # 光比的补光是量出来的（MEASURE=1 量球的亮面和暗面），见 进度.md
        'L_r2':    dict(key=(-70, 30, 6, 3.0, 600), fill=FILL_R[2]),
        'L_r4':    dict(key=(-70, 30, 6, 3.0, 600), fill=FILL_R[4]),
        'L_r16':   dict(key=(-70, 30, 6, 3.0, 600), fill=FILL_R[16]),
        'L_win_ok':  dict(window=True, fill=0.12),
        'L_win_bad': dict(window=True, fill=0.12, hot=True),
        'L_day':     dict(key=(-80, 28, 6, 4.0, 650, 6500), fill=0.14, fillK=7000),
        'L_sunset':  dict(key=(78, 9, 7, 0.35, 900, 2600), fill=0.1, fillK=3400),
    }[ENV]
    fill = float(os.environ.get('FILL', P['fill']))
    bg = wn['Background']; bg.inputs['Color'].default_value = (*[0.6 * v for v in kelvin_rgb(P.get('fillK', 6000))], 1)
    bg.inputs['Strength'].default_value = fill
    if 'key' in P:
        az, el, d, size, en = P['key'][:5]; K = P['key'][5] if len(P['key']) > 5 else 5600
        if float(os.environ.get('KEY', 1)) > 0:
            area(sph(T, az, el, d), T, size, en * float(os.environ.get('KEY', 1)), K)
    if P.get('rim'):    # 背后左右两条窄长的灯，勾出轮廓
        for sx in (-1, 1):
            for c in (Vector((-0.6, 0, 0.15)), Vector((1.4, -0.15, 0.15))):   # 每个物体后面各两条，贴得近一点，只勾边不照墙
                area(T + c + Vector((sx * 0.9, 1.6, 0.05)), T + c, 0.12, 320, 6000, size_y=1.2)
    if P.get('window'):  # 画面左后方一扇看得见的窗：发光面板 + 窗棂，窗的位置也放一盏同形状的面光
        win_c = Vector((-2.1, 4.5, 1.7))
        bpy.ops.mesh.primitive_plane_add(size=1, location=win_c); wp = bpy.context.object
        wp.scale = (1.7, 2.2, 1); wp.rotation_euler = (math.radians(90), 0, 0)
        wm, wb, _, _ = new_mat('window'); setp(wb, base=(1, 1, 1), emit_color=kelvin_rgb(6500), emit=6); wp.data.materials.append(wm)
        dark = simple('frame', (0.03, 0.03, 0.03), 0.6)
        box(win_c + Vector((0, -0.03, 0)), (0.06, 0.04, 2.2), dark); box(win_c + Vector((0, -0.03, 0)), (1.7, 0.04, 0.06), dark)
        lw = area(win_c + Vector((0, -0.1, 0)), T, 1.7, 1400, 6500, size_y=2.2)
        if P.get('hot'):   # 棚拍的小硬灯：右前上方，压过窗光
            lw.data.energy = 500
            area(sph(T, 45, 50, 5), T, 0.25, 1100, 5200)
    key_color_neutral = True


def card(loc, size, rot, emit=None):
    """产品摄影的反光板：发光竖条给金属一条干净的亮边，黑旗给一块暗，都不进镜头。"""
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc); c = bpy.context.object
    c.scale = (*size, 1); c.rotation_euler = rot
    mm, bn, _, _ = new_mat('card')
    if emit:
        setp(bn, base=(1, 1, 1), emit_color=(1, 1, 1), emit=emit)
    else:
        setp(bn, base=(0.005, 0.005, 0.005), rough=1.0)
    c.data.materials.append(mm); c.visible_camera = False
    return c


if ENV == 'studio':
    card((-3.2, 1.0, 1.8), (0.9, 4.0), (0, math.radians(90), math.radians(-20)), emit=6)
    card((4.8, 1.0, 1.8), (0.9, 4.0), (0, math.radians(90), math.radians(25)), emit=4)
    card((0.8, 2.5, 5.0), (7.0, 4.0), (math.radians(-25), 0, 0))

# ---------- 相机 ----------
# wide / macro：材质库用；win：低一点、平一点，看得见后面的窗；alt1-3：「前后镜头」那组的三个机位
if VIEW == 'wide':
    loc, tgt = CAM_WIDE, TARGET_WIDE
elif VIEW == 'macro':
    loc, tgt = CAM_MACRO, TARGET_MACRO
elif VIEW == 'win':
    loc, tgt = Vector((0.7, -5.5, 1.6)), Vector((0.7, 0, 0.7))
else:
    az, el, d = {'alt1': (-25, 30, 5.2), 'alt2': (20, 18, 4.2), 'alt3': (0, 50, 6.5)}[VIEW]
    tgt = TARGET_WIDE; loc = sph(tgt, az, el, d)
bpy.ops.object.camera_add(location=loc); cam = bpy.context.object; sc.camera = cam
cam.data.sensor_fit = 'VERTICAL'; cam.data.angle = math.radians(30 if VIEW == 'macro' else 32)
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
if VIEW == 'macro':   # 特写开浅景深，像微距产品照
    cam.data.dof.use_dof = True; cam.data.dof.focus_distance = (tgt - loc).length; cam.data.dof.aperture_fstop = 2.8

# ---------- 渲染设置 ----------
sc.render.engine = 'CYCLES'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
sc.cycles.max_bounces = 16; sc.cycles.transmission_bounces = 16; sc.cycles.glossy_bounces = 8
sc.cycles.device = 'CPU'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dt in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
        try:
            prefs.compute_device_type = dt
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == dt]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == dt
            sc.cycles.device = 'GPU'
            print('DEVICE', dt, [d.name for d in gpus])
            break
except Exception as e:
    print('GPU setup failed, using CPU:', e)
if sc.cycles.device == 'CPU':
    print('DEVICE CPU')
sc.view_settings.view_transform = 'AgX'
sc.render.resolution_x = W; sc.render.resolution_y = round(W * 9 / 16); sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'; sc.render.filepath = OUT
bpy.ops.render.render(write_still=True)
sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 92
bpy.data.images['Render Result'].save_render(os.path.splitext(OUT)[0] + '.jpg', scene=sc)
print('DONE', OUT)
if os.environ.get('MEASURE'):   # 量球上亮面、暗面两点的线性亮度（不经过色调映射）
    from bpy_extras.object_utils import world_to_camera_view
    ex = os.path.splitext(OUT)[0] + '.exr'
    sc.render.image_settings.file_format = 'OPEN_EXR'; bpy.data.images['Render Result'].save_render(ex, scene=sc)
    im = bpy.data.images.load(ex); px = im.pixels[:]; w, h = im.size
    c = Vector((2.05, -0.15, 0.6))
    for name, n in (('LIT', Vector((-1, -0.7, 0.35))), ('DARK', Vector((1, -0.9, 0.1)))):
        q = world_to_camera_view(sc, cam, c + n.normalized() * 0.6)
        i = (int(q.y * h) * w + int(q.x * w)) * 4
        print('MEASURE', name, sum(px[i:i + 3]) / 3)
