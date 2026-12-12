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
LEATHER = float(os.environ.get('LEATHER', '38'))  # 荔枝纹颗粒密度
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
    """皮革（荔枝纹）：一颗颗鼓起的小圆粒（Voronoi 平滑 F1）+ 粒和粒之间的细褶 + 更细的毛孔；
    粒顶被摸得亮一点、颜色浅一点，褶里暗、哑。外面再薄薄一层油蜡光（清漆 0.25）。之前只有裂纹没有鼓粒，像晒干的泥。"""
    m, b, N, L = new_mat('body'); setp(b, rough=0.45, coat=0.25, coat_rough=0.35, sheen=0.15, sheen_rough=0.3)
    v = obj_coords(N, L)
    vo = N.new('ShaderNodeTexVoronoi'); vo.feature = 'SMOOTH_F1'; vo.inputs['Scale'].default_value = LEATHER
    vo.inputs['Smoothness'].default_value = 0.6; L.new(v, vo.inputs['Vector'])
    ve = N.new('ShaderNodeTexVoronoi'); ve.feature = 'DISTANCE_TO_EDGE'; ve.inputs['Scale'].default_value = LEATHER
    L.new(v, ve.inputs['Vector'])
    dome = N.new('ShaderNodeMapRange'); dome.inputs['From Min'].default_value = 0.0; dome.inputs['From Max'].default_value = 0.55
    dome.inputs['To Min'].default_value = 1.0; dome.inputs['To Max'].default_value = 0.0; L.new(vo.outputs['Distance'], dome.inputs['Value'])
    crease = N.new('ShaderNodeMapRange'); crease.inputs['From Min'].default_value = 0.0; crease.inputs['From Max'].default_value = 0.06
    L.new(ve.outputs['Distance'], crease.inputs['Value'])            # 0 = 褶里, 1 = 粒上
    pores = noise(N, L, v, LEATHER * 9, detail=2, rough=0.5)
    h1 = N.new('ShaderNodeMath'); h1.operation = 'MULTIPLY'; L.new(dome.outputs['Result'], h1.inputs[0]); L.new(crease.outputs['Result'], h1.inputs[1])
    h = N.new('ShaderNodeMath'); h.operation = 'MULTIPLY_ADD'; h.inputs[1].default_value = 0.12
    L.new(pores.outputs['Fac'], h.inputs[0]); L.new(h1.outputs['Value'], h.inputs[2])
    bump_from(N, L, b, h.outputs['Value'], 1.0, 0.006)
    col = N.new('ShaderNodeMix'); col.data_type = 'RGBA'
    col.inputs[6].default_value = (0.03, 0.012, 0.005, 1); col.inputs[7].default_value = (0.068, 0.029, 0.012, 1)
    L.new(h1.outputs['Value'], col.inputs['Factor']); L.new(col.outputs[2], b.inputs['Base Color'])
    rough_range(N, L, b, h1.outputs['Value'], 0.62, 0.34)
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


def scene_board(kind):
    """电路板：green = 亮面绿油 + 沉金焊盘 / 金手指；black = 哑黑阻焊 + 镀锡焊盘 + 白色丝印 + 冲压屏蔽罩。
    走线是阻焊层下面的铜：凸起一点、颜色浅一点。"""
    if kind == 'green':
        mask = simple('mask', (0.02, 0.2, 0.07), 0.2, coat=0.7); trace = simple('trace', (0.05, 0.34, 0.12), 0.2, coat=0.7)
        pad = m_polished((1.0, 0.77, 0.34), 0.32, name='enig')
    else:
        mask = simple('mask', (0.012, 0.012, 0.014), 0.55); trace = simple('trace', (0.035, 0.035, 0.04), 0.5)
        pad = m_blasted((0.8, 0.8, 0.8), 0.25, name='tin')
    box((0, 0, 0.04), (3.4, 2.2, 0.08), mask, bevel=0.01, seg=2)
    silver = m_polished((0.9, 0.9, 0.9), 0.2, name='silver')
    for i in range(14):   # 金手指 / 边缘焊盘
        box((-1.3 + i * 0.2, -1.0, 0.081), (0.12, 0.3, 0.004), pad)
    epoxy = simple('epoxy', (0.025, 0.025, 0.027), 0.5)
    box((0.2, 0.25, 0.14), (0.9, 0.9, 0.12), epoxy, bevel=0.01, seg=2)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.01, location=(-0.15, -0.1, 0.2), vertices=24); obj_add(bpy.context.object, simple('dot', (0.06, 0.06, 0.065), 0.3))
    for side in range(4):   # 芯片引脚
        for i in range(8):
            t = -0.35 + i * 0.1
            x, y = [(t, -0.22), (t, 0.72), (-0.27, 0.25 + t), (0.67, 0.25 + t)][side]
            box((x, y, 0.09), (0.05, 0.08, 0.02) if side < 2 else (0.08, 0.05, 0.02), silver)
    for i in range(8):     # 引脚扇出到金手指的走线（不交叉）
        xp = 0.2 - 0.35 + i * 0.1; xf = -1.3 + (i + 3) * 0.2
        seg((xp, -0.26), (xp, -0.4), 0.035, 0.008, trace, 0.082)
        seg((xp, -0.4), (xf, -0.68), 0.035, 0.0088, trace, 0.082)
        seg((xf, -0.68), (xf, -0.86), 0.035, 0.0096, trace, 0.082)
    for i in range(6):     # 芯片右边往上走的一组
        y = 0.0 + i * 0.1
        seg((0.7, y), (1.0, y), 0.03, 0.008, trace, 0.082); seg((1.0, y), (1.3, y + 0.3), 0.03, 0.0088, trace, 0.082)
    for (x, y) in [(-0.9, -0.2), (-0.7, 0.9), (1.45, 0.55), (-1.4, 0.0), (0.9, -0.5), (-0.4, 0.95)]:   # 过孔
        bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=0.006, location=(x, y, 0.082), vertices=24); obj_add(bpy.context.object, pad)
    cap = simple('cap', (0.35, 0.25, 0.15), 0.4)
    for (x, y) in [(-1.1, 0.6), (-0.9, 0.6), (-1.1, 0.2), (1.2, -0.3), (1.2, 0.1)]:
        box((x, y, 0.12), (0.12, 0.24, 0.08), cap, bevel=0.01, seg=2)
        box((x, y - 0.1, 0.12), (0.125, 0.05, 0.085), silver); box((x, y + 0.1, 0.12), (0.125, 0.05, 0.085), silver)
    if kind == 'black':
        silk = simple('silk', (0.8, 0.8, 0.77), 0.7)
        for (cx, cy, w, h2) in [(0.2, 0.25, 1.15, 1.15), (-1.0, 0.4, 0.5, 0.75)]:   # 白色丝印框
            for (p0, p1) in [((cx - w / 2, cy - h2 / 2), (cx + w / 2, cy - h2 / 2)), ((cx + w / 2, cy - h2 / 2), (cx + w / 2, cy + h2 / 2)),
                             ((cx + w / 2, cy + h2 / 2), (cx - w / 2, cy + h2 / 2)), ((cx - w / 2, cy + h2 / 2), (cx - w / 2, cy - h2 / 2))]:
                seg(p0, p1, 0.018, 0.004, silk, 0.084)
        shield = m_brushed((0.85, 0.85, 0.84), 0.2, 0.4, name='shield')   # 冲压的镀锡钢屏蔽罩
        box((1.25, -0.45, 0.16), (0.75, 0.7, 0.16), shield, bevel=0.015, seg=3)
    return Vector((0, -0.1, 0.05)), Vector((0.2, 0.1, 0.12)), Vector((0.4, -4.2, 3.4)), Vector((0.9, -1.25, 0.95))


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
if ENV in ('studio', 'interior'):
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
