"""Сцена на OpenGL 3.3 (moderngl): небо, земля, площадка, ракета, факел, частицы, след, пост-обработка.

Контекст — без окна (`create_standalone_context`). В WSL работает через WSLg (Mesa D3D12),
на чистом Linux без GPU — через llvmpipe, только медленнее.
"""
from __future__ import annotations

import moderngl
import numpy as np

from . import meshes, shaders
from .camera import look_at, ortho, perspective
from .effects import FIN_RANGE, Effects, gimbal_matrix, nozzle_world, plume_length
from .replay import State

SUN_DIR = np.array([-0.62, -0.74, 0.26])
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)
ROCKET_TEXT = "Кисель в АйТи"


def mat(m: np.ndarray) -> bytes:
    return np.asarray(m, dtype="f4").T.tobytes()


def model_matrix(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, pos
    return m


class Renderer:
    def __init__(self, width: int, height: int, samples: int = 4):
        self.w, self.h = width, height
        self.ctx = moderngl.create_standalone_context(require=330)
        ctx = self.ctx
        self.info = ctx.info["GL_RENDERER"]

        # кадр в HDR с MSAA и его «разрешённая» копия
        self.msaa_fbo = ctx.framebuffer(
            color_attachments=[ctx.renderbuffer((width, height), 4, samples=samples, dtype="f2")],
            depth_attachment=ctx.depth_renderbuffer((width, height), samples=samples))
        self.scene_tex = ctx.texture((width, height), 4, dtype="f2")
        self.scene_tex.repeat_x = self.scene_tex.repeat_y = False
        self.scene_fbo = ctx.framebuffer(color_attachments=[self.scene_tex])
        # цепочка уровней для свечения
        self.bloom_tex, self.bloom_fbo, self.up_tex, self.up_fbo = [], [], [], []
        w, h = width // 2, height // 2
        for _ in range(6):
            for texs, fbos in ((self.bloom_tex, self.bloom_fbo), (self.up_tex, self.up_fbo)):
                t = ctx.texture((max(w, 1), max(h, 1)), 4, dtype="f2")
                t.repeat_x = t.repeat_y = False
                texs.append(t)
                fbos.append(ctx.framebuffer(color_attachments=[t]))
            w, h = w // 2, h // 2
        self.out_tex = ctx.texture((width, height), 4)
        self.out_fbo = ctx.framebuffer(color_attachments=[self.out_tex])
        # карта теней от солнца (только ракета)
        self.shadow_tex = ctx.depth_texture((2048, 2048))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)

        P = lambda vs, fs: ctx.program(vertex_shader=vs, fragment_shader=fs)  # noqa: E731
        self.p_sky = P(shaders.SKY_VS, shaders.SKY_FS)
        self.p_obj = P(shaders.OBJECT_VS, shaders.OBJECT_FS)
        self.p_ground = P(shaders.GROUND_VS, shaders.GROUND_FS)
        self.p_shadow = P(shaders.SHADOW_VS, shaders.SHADOW_FS)
        self.p_plume = P(shaders.PLUME_VS, shaders.PLUME_FS)
        self.p_sprite = P(shaders.SPRITE_VS, shaders.SPRITE_FS)
        self.p_ribbon = P(shaders.RIBBON_VS, shaders.RIBBON_FS)
        self.p_bright = P(shaders.QUAD_VS, shaders.BRIGHT_FS)
        self.p_down = P(shaders.QUAD_VS, shaders.DOWN_FS)
        self.p_up = P(shaders.QUAD_VS, shaders.UP_FS)
        self.p_final = P(shaders.QUAD_VS, shaders.FINAL_FS)

        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.quad = {p: ctx.vertex_array(p, [(quad, "2f", "in_pos")], mode=moderngl.TRIANGLE_STRIP)
                     for p in (self.p_sky, self.p_bright, self.p_down, self.p_up, self.p_final)}
        # земля: полярная сетка рельефа вокруг площадки + дальняя плоскость до горизонта
        terrain = ctx.buffer(meshes.terrain_grid().tobytes())
        self.terrain_vao = ctx.vertex_array(self.p_ground, [(terrain, "2f", "in_pos")])
        S = 30000.0              # до самого горизонта: дальше — горы в шейдере неба
        ground = ctx.buffer(np.array([-S, -S, S, -S, -S, S, S, S], dtype="f4").tobytes())
        self.ground_vao = ctx.vertex_array(self.p_ground, [(ground, "2f", "in_pos")],
                                           mode=moderngl.TRIANGLE_STRIP)

        def mesh_vaos(data):
            buf = ctx.buffer(data.tobytes())
            return (ctx.vertex_array(self.p_obj, [(buf, "3f 3f", "in_pos", "in_normal")]),
                    ctx.vertex_array(self.p_shadow, [(buf, "3f 3x4", "in_pos")]))

        self.body = mesh_vaos(meshes.rocket_body())
        self.fin = mesh_vaos(meshes.grid_fin())
        self.bell = mesh_vaos(meshes.engine_bell())
        self.pad = mesh_vaos(meshes.pad())
        self.cube = mesh_vaos(meshes.unit_box())
        self.foot = mesh_vaos(meshes.foot_pad())
        self.segments = [mesh_vaos(meshes.hull_segment(z0, z1)) for z0, z1 in meshes.HULL_SEGMENTS]
        plume = ctx.buffer(meshes.plume_cone().tobytes())
        self.plume_vao = ctx.vertex_array(self.p_plume, [(plume, "3f 3f 1f", "in_pos", "in_normal", "in_u")])

        corners = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.sprite_buf = ctx.buffer(reserve=9 * 4 * 8000, dynamic=True)
        self.sprite_vao = ctx.vertex_array(self.p_sprite, [
            (corners, "2f", "in_corner"),
            (self.sprite_buf, "3f 1f 4f 1f/i", "i_pos", "i_size", "i_color", "i_seed")],
            mode=moderngl.TRIANGLE_STRIP)
        self.ribbon_buf = ctx.buffer(reserve=7 * 4 * 2 * 4000, dynamic=True)
        self.ribbon_vao = ctx.vertex_array(self.p_ribbon, [(self.ribbon_buf, "3f 4f", "in_pos", "in_color")],
                                           mode=moderngl.TRIANGLE_STRIP)
        self.streak_buf = ctx.buffer(reserve=7 * 4 * 6 * 600, dynamic=True)
        self.streak_vao = ctx.vertex_array(self.p_ribbon, [(self.streak_buf, "3f 4f", "in_pos", "in_color")])
        # надпись на корпусе: текстура с альфой, шрифт с кириллицей
        self.text_tex, self.text_aspect = self._text_texture(ROCKET_TEXT)
        # огни вокруг площадки
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        self.pad_lights = np.stack([np.cos(a) * 13.5, np.sin(a) * 13.5, np.full_like(a, 0.12)], 1)

    # --- служебное -----------------------------------------------------------------------------
    def _text_texture(self, text: str):
        from PIL import Image, ImageDraw

        from .hud import font
        f = font("bold", 220)
        left, top, right, bottom = f.getbbox(text)
        pad = 24
        w, h = right - left + 2 * pad, bottom - top + 2 * pad
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((pad - left, pad - top), text, font=f, fill=(255, 255, 255, 255))
        tex = self.ctx.texture((w, h), 4, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 8.0
        tex.repeat_x = tex.repeat_y = False
        return tex, w / h

    def _set(self, prog, **kw):
        for k, v in kw.items():
            if k in prog:
                prog[k].value = v
            elif "u_" + k in prog:
                prog["u_" + k].value = v

    def _common(self, prog, cam, extra: dict | None = None):
        for name, val in {"u_sun_dir": tuple(SUN_DIR), "u_cam": tuple(cam)}.items():
            if name in prog:
                prog[name].value = val
        for name, val in (extra or {}).items():
            if name in prog:
                prog[name].value = val

    # --- кадр ----------------------------------------------------------------------------------
    def render(self, st: State, fx: Effects, trail: np.ndarray, eye, target, fov: float,
               time: float, trail_color=(0.35, 0.85, 1.0), fade: float = 1.0,
               draw_rocket: bool = True, ribbons=(), speed_blur: float = 0.0) -> np.ndarray:
        ctx = self.ctx
        view = look_at(np.asarray(eye, float), np.asarray(target, float))
        proj = perspective(fov, self.w / self.h, 0.25, 60000.0)
        vp = proj @ view

        rocket_m = model_matrix(st.rot, st.pos)
        parts = self._rocket_parts(st, rocket_m) if draw_rocket else []
        parts += self._chunk_parts(fx)

        # 1. тень от солнца: ортокамера вокруг ракеты (после взрыва — шире, на обломки)
        center = fx.boom_at if fx.exploded else st.pos
        light_view = look_at(center + SUN_DIR * 300.0, center)
        light_vp = ortho(30.0 if fx.exploded else 7.0, 1.0, 900.0) @ light_view
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.p_shadow["u_light_vp"].write(mat(light_vp))
        for vaos, m, *_ in parts:
            self.p_shadow["u_model"].write(mat(m))
            vaos[1].render()

        # 2. сцена в HDR
        fbo = self.msaa_fbo
        fbo.use()
        ctx.viewport = (0, 0, self.w, self.h)
        fbo.clear(0, 0, 0, 1, depth=1.0)
        exit_w, jet = nozzle_world(st)
        engine_pos = exit_w + jet * 1.2
        light_kw = {
            "u_engine_pos": tuple(engine_pos), "u_engine_power": float(st.power),
            "u_flash": float(fx.flash), "u_flash_pos": tuple(fx.flash_pos + [0, 0, 1.0]),
        }

        ctx.disable(moderngl.DEPTH_TEST)
        self._common(self.p_sky, eye)
        self.p_sky["u_inv_vp"].write(mat(np.linalg.inv(vp)))
        self.p_sky["u_px"].value = float(np.radians(fov) / self.h)
        self.quad[self.p_sky].render()
        ctx.enable(moderngl.DEPTH_TEST)

        self.shadow_tex.use(location=0)
        self.text_tex.use(location=1)
        for prog in (self.p_ground, self.p_obj):
            self._common(prog, eye, light_kw)
            prog["u_shadow"].value = 0
            prog["u_light_vp"].write(mat(light_vp))
            prog["u_vp"].write(mat(vp))
        self.p_obj["u_text"].value = 1
        self.p_obj["u_text_aspect"].value = float(self.text_aspect)
        self._set(self.p_ground, u_shock=tuple(fx.shock), u_scorch=tuple(fx.scorch))
        self._set(self.p_ground, u_disp=1.0, u_zoff=0.0)
        self.terrain_vao.render()
        self._set(self.p_ground, u_disp=0.0, u_zoff=-14.0)     # за краем сетки, ниже долин
        self.ground_vao.render()

        self.p_obj["u_model"].write(mat(np.eye(4)))
        self.p_obj["u_kind"].value = 2
        self.pad[0].render()
        for vaos, m, kind, albedo, heat in parts:
            self.p_obj["u_model"].write(mat(m))
            self.p_obj["u_kind"].value = kind
            self.p_obj["u_albedo"].value = albedo
            self.p_obj["u_heat"].value = heat
            vaos[0].render()

        # 3. прозрачное: след, факел, частицы, огни — без записи глубины
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        fbo.depth_mask = False
        self._draw_trail(trail, eye, vp, trail_color)
        for pts, color, alpha, width in ribbons:
            self._draw_ribbon(pts, eye, vp, color, alpha, width)
        self._draw_streaks(fx, st, eye, vp)
        if draw_rocket and st.power > 0:
            self._draw_plume(st, exit_w, jet, vp, eye, time)
        self._draw_sprites(fx, st, view, proj, eye, time)
        fbo.depth_mask = True
        ctx.disable(moderngl.BLEND)

        # 4. пост-обработка: размытие от скорости — к экранной точке ракеты
        ctx.copy_framebuffer(self.scene_fbo, self.msaa_fbo)
        c = vp @ np.array([*st.pos, 1.0])
        blur_c = (c[:2] / c[3] * 0.5 + 0.5) if c[3] > 0 else np.array([0.5, 0.5])
        return self._post(time, fade, blur_c, speed_blur)

    def _chunk_parts(self, fx: Effects):
        """Обломки после взрыва: те же меши, что у ракеты, со своей позой."""
        out = []
        for c in fx.chunks:
            pose = model_matrix(c["rot"], c["pos"]) @ c["base"]
            name = c["name"]
            if name.startswith("seg"):
                out.append((self.segments[int(name[3:])], pose, 0, (0.8, 0.8, 0.8), 0.0))
            elif name == "fin":
                out.append((self.fin, pose, 1, (0.18, 0.18, 0.19), 0.0))
            elif name == "bell":
                out.append((self.bell, pose, 3, (0.08, 0.08, 0.09), 0.5 * max(c["burn"], 0.0) / 7.0))
            else:
                out.append((self.cube, pose, 1, (0.10, 0.10, 0.11), 0.0))
        return out

    def _rocket_parts(self, st: State, rocket_m: np.ndarray):
        white, dark = (0.85, 0.86, 0.87), (0.08, 0.08, 0.09)
        parts = [(self.body, rocket_m, 0, white, 0.0)]
        # опоры: стойка от шарнира к пятке, шток от корпуса к пятке, тарелка пятки
        for k in range(4):
            hinge, hip, foot = meshes.leg_points(k, st.legs)
            leg_col = (0.10, 0.10, 0.11)
            parts.append((self.cube, rocket_m @ meshes.strut_matrix(hinge, foot, 0.065), 1, leg_col, 0.0))
            parts.append((self.cube, rocket_m @ meshes.strut_matrix(hip, foot, 0.04), 1, (0.30, 0.30, 0.32), 0.0))
            fm = np.eye(4)
            fm[:3, 3] = foot
            parts.append((self.foot, rocket_m @ fm, 1, leg_col, 0.0))
        for k, (offset, angle) in enumerate(meshes.FIN_MOUNTS):
            m = np.eye(4)
            m[:3, 3] = offset
            m = m @ meshes.rot_z(angle)
            defl = np.eye(4)
            a = st.finlets[k] * FIN_RANGE
            defl[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            parts.append((self.fin, rocket_m @ m @ defl, 1, (0.18, 0.18, 0.19), 0.0))
        g = np.eye(4)
        g[:3, :3] = gimbal_matrix(st)
        g[:3, 3] = meshes.GIMBAL_PIVOT
        parts.append((self.bell, rocket_m @ g, 3, dark, float(st.power)))
        return parts

    def _draw_plume(self, st, exit_w, jet, vp, eye, time):
        L = plume_length(st)
        # базис: ось z конуса = против струи
        z = -jet
        x = np.cross(z, [0.3, 0.1, 0.9])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        for scale_r, scale_l, power, core in ((0.50 + 0.25 * st.power, L, 1.4 * st.power + 0.35, 0.0),
                                              (0.20, L * 0.5, 2.2 * st.power + 0.6, 1.0)):
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2] = x * scale_r, y * scale_r, z * scale_l
            m[:3, 3] = exit_w
            self.p_plume["u_model"].write(mat(m))
            self.p_plume["u_vp"].write(mat(vp))
            self._common(self.p_plume, eye, {"u_power": power, "u_time": time, "u_len": scale_l,
                                             "u_core": core})
            self.plume_vao.render()

    def _draw_trail(self, trail: np.ndarray, eye, vp, color):
        if len(trail) < 2:
            return
        pts = trail[::2] if len(trail) > 1500 else trail
        pts = np.vstack([pts, trail[-1:]])
        n = len(pts)
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        to_cam = np.asarray(eye) - pts
        dist = np.linalg.norm(to_cam, axis=1, keepdims=True)
        side = np.cross(tang, to_cam / np.maximum(dist, 1e-6))
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        width = 0.05 + 0.0022 * dist
        age = np.linspace(0, 1, n)[:, None]
        alpha = 0.15 + 0.85 * age ** 2
        # у самой ракеты след гаснет, чтобы не перечёркивать её
        near = np.linalg.norm(pts - pts[-1], axis=1, keepdims=True)
        alpha *= np.clip((near - 3.0) / 6.0, 0.0, 1.0)
        col = np.hstack([np.tile(np.asarray(color) * 1.6, (n, 1)), alpha * 0.9])
        a = np.hstack([pts + side * width, col])
        b = np.hstack([pts - side * width, col])
        strip = np.empty((2 * n, 7), dtype="f4")
        strip[0::2], strip[1::2] = a, b
        self.ribbon_buf.orphan(strip.nbytes)
        self.ribbon_buf.write(strip.tobytes())
        self.p_ribbon["u_vp"].write(mat(vp))
        self.ribbon_vao.render(vertices=2 * n)

    def _draw_ribbon(self, pts: np.ndarray, eye, vp, color, alpha: np.ndarray, width: float):
        """Лента вдоль точек, повёрнутая к камере (срывные следы с рулей)."""
        n = len(pts)
        if n < 2:
            return
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        to_cam = np.asarray(eye) - pts
        dist = np.linalg.norm(to_cam, axis=1, keepdims=True)
        side = np.cross(tang, to_cam / np.maximum(dist, 1e-6))
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        w = width + 0.0008 * dist
        col = np.hstack([np.tile(np.asarray(color, float), (n, 1)), np.asarray(alpha, float).reshape(-1, 1)])
        strip = np.empty((2 * n, 7), dtype="f4")
        strip[0::2] = np.hstack([pts + side * w, col])
        strip[1::2] = np.hstack([pts - side * w, col])
        self.ribbon_buf.orphan(strip.nbytes)
        self.ribbon_buf.write(strip.tobytes())
        self.p_ribbon["u_vp"].write(mat(vp))
        self.ribbon_vao.render(vertices=2 * n)

    def _draw_streaks(self, fx: Effects, st: State, eye, vp):
        """Пылинки воздуха, смазанные движением: отрезок вдоль скорости падения."""
        if not len(fx.air):
            return
        speed = float(np.linalg.norm(st.vel))
        k = float(np.clip((speed - 12.0) / 50.0, 0.0, 1.0))
        if k <= 0:
            return
        p0 = fx.air
        p1 = fx.air + st.vel * 0.045             # «выдержка» — длина мазка
        d = p1 - p0
        to_cam = np.asarray(eye) - p0
        dist = np.linalg.norm(to_cam, axis=1, keepdims=True)
        side = np.cross(d, to_cam)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        w = 0.012 + 0.0011 * dist
        a = (0.16 * k * np.clip(1.0 - dist / 45.0, 0, 1) * np.clip((dist - 2.0) / 4.0, 0, 1)).reshape(-1, 1)
        col = np.hstack([np.tile([1.0, 0.92, 0.85], (len(p0), 1)), a])
        v = [np.hstack([p, col]) for p in (p0 + side * w, p0 - side * w, p1 + side * w * 0.3, p1 - side * w * 0.3)]
        tris = np.stack([v[0], v[1], v[2], v[1], v[3], v[2]], 1).reshape(-1, 7).astype("f4")
        self.streak_buf.orphan(tris.nbytes)
        self.streak_buf.write(tris.tobytes())
        self.p_ribbon["u_vp"].write(mat(vp))
        self.streak_vao.render(vertices=len(tris))

    def _draw_sprites(self, fx: Effects, st: State, view, proj, eye, time):
        smoke = fx.smoke.sprites()
        glow = fx.glow.sprites()
        extra = []
        # огни площадки мигают по кругу
        for k, p in enumerate(self.pad_lights):
            on = 0.35 + 0.65 * (np.sin(time * 4.0 - k * 0.8) > 0.6)
            # размер растёт с расстоянием: кольцо огней видно как цель даже с высоты падения
            size = max(0.16, 0.0045 * float(np.linalg.norm(p - np.asarray(eye))))
            extra.append([*p, size, 3.2 * on, 1.1 * on, 0.25 * on, 0.0, 0.0])
        if st.power > 0:
            exit_w, jet = nozzle_world(st)
            extra.append([*(exit_w + jet * 0.25), 0.45 + 0.3 * st.power, 5.0, 3.4, 2.2, 0.0, 0.0])
        if fx.flash > 0.02:
            extra.append([*(fx.flash_pos + [0, 0, 1.0]), 5.0 * fx.flash, 4.0 * fx.flash, 1.8 * fx.flash,
                          0.5 * fx.flash, 0.0, 0.0])
        data = np.vstack([fx.static_sprites(eye), smoke, glow, np.asarray(extra, dtype="f4").reshape(-1, 9)])
        if len(data) == 0:
            return
        # дым — от дальнего к ближнему, свечение порядка не требует
        depth = np.linalg.norm(data[:, :3] - np.asarray(eye), axis=1)
        data = data[np.argsort(-depth)]
        data = data[-8000:]
        self.sprite_buf.orphan(data.nbytes)
        self.sprite_buf.write(data.astype("f4").tobytes())
        self.p_sprite["u_view"].write(mat(view))
        self.p_sprite["u_proj"].write(mat(proj))
        self._common(self.p_sprite, eye)
        self.sprite_vao.render(instances=len(data))

    def _post(self, time: float, fade: float, blur_c=(0.5, 0.5), blur: float = 0.0) -> np.ndarray:
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST)
        # яркое -> уменьшение по уровням -> сложение обратно
        self.bloom_fbo[0].use()
        self.scene_tex.use(0)
        self.p_bright["u_tex"].value = 0
        self.p_bright["u_threshold"].value = 1.1
        self.quad[self.p_bright].render()
        for i in range(1, len(self.bloom_tex)):
            self.bloom_fbo[i].use()
            self.bloom_tex[i - 1].use(0)
            self.p_down["u_tex"].value = 0
            self.quad[self.p_down].render()
        last = len(self.bloom_tex) - 1
        src = self.bloom_tex[last]
        for i in range(last - 1, -1, -1):
            self.up_fbo[i].use()
            src.use(0)
            self.bloom_tex[i].use(1)
            self.p_up["u_tex"].value = 0
            self.p_up["u_base"].value = 1
            self.p_up["u_mix"].value = 0.85
            self.quad[self.p_up].render()
            src = self.up_tex[i]
        self.out_fbo.use()
        ctx.viewport = (0, 0, self.w, self.h)
        self.scene_tex.use(0)
        src.use(1)
        self.p_final["u_scene"].value = 0
        self.p_final["u_bloom"].value = 1
        self.p_final["u_exposure"].value = 0.85
        self.p_final["u_bloom_k"].value = 0.22
        self._set(self.p_final, u_fade=fade, u_blur_c=tuple(float(x) for x in blur_c), u_blur=float(blur),
                  u_streak=0.012)
        self.quad[self.p_final].render()
        raw = self.out_fbo.read(components=3)
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.h, self.w, 3)
        return img[::-1].copy()
