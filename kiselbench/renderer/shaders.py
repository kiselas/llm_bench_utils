"""GLSL-шейдеры рендера. Всё в HDR (RGBA16F), тональная компрессия — в финальном проходе."""

COMMON = """
uniform vec3 u_sun_dir;      // направление НА солнце
uniform vec3 u_cam;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), u.x),
               mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return s;
}
float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}
// закатное небо без солнечного диска — им же красится дымка
vec3 haze_color(vec3 d) {
    float y = d.z;
    vec3 zenith = vec3(0.012, 0.022, 0.075);
    vec3 mid = vec3(0.075, 0.085, 0.21);
    vec3 low = vec3(0.42, 0.20, 0.26);
    vec3 horizon = vec3(1.30, 0.50, 0.19);
    vec3 c = mix(horizon, low, smoothstep(0.0, 0.08, y));
    c = mix(c, mid, smoothstep(0.06, 0.30, y));
    c = mix(c, zenith, smoothstep(0.25, 0.85, y));
    c = mix(c, horizon * 0.55, smoothstep(0.0, -0.1, y));
    // закат светится со стороны солнца сильнее, с противоположной — холодная синева
    vec2 hz = normalize(d.xy + 1e-5);
    float side = clamp(dot(hz, normalize(u_sun_dir.xy)) * 0.5 + 0.5, 0.0, 1.0);
    c *= mix(vec3(0.55, 0.62, 0.95), vec3(1.15, 1.0, 0.9), side * (1.0 - smoothstep(0.0, 0.5, y)) + smoothstep(0.0, 0.5, y) * 0.5);
    float s = max(dot(d, u_sun_dir), 0.0);
    c += vec3(1.6, 0.62, 0.20) * pow(s, 5.0) * 0.55 * (1.0 - smoothstep(0.0, 0.6, y));
    c += vec3(2.6, 1.15, 0.42) * pow(s, 40.0) * 1.1;
    return c;
}
// гряды гор на горизонте: дальняя в дымке, ближняя — силуэт; .a — покрытие
vec4 mountains(vec3 d, float px) {
    float el = d.z;
    vec2 ring = normalize(d.xy + 1e-5);
    float h1 = 0.010 + 0.034 * pow(fbm(ring * 2.6 + 5.0), 1.6);
    float h2 = 0.002 + 0.020 * pow(fbm(ring * 5.5 + 21.0), 2.0) + 0.004 * vnoise(ring * 40.0);
    float a1 = smoothstep(h1 + px, h1 - px, el);
    float a2 = smoothstep(h2 + px, h2 - px, el);
    vec3 base = haze_color(vec3(d.xy, 0.0));
    float sunside = clamp(dot(ring, normalize(u_sun_dir.xy)) * 0.5 + 0.5, 0.0, 1.0);  // pow(<0) = NaN
    vec3 far = mix(base, vec3(0.20, 0.12, 0.22), 0.55 - 0.25 * sunside);
    far = mix(far, base, smoothstep(h1, -0.01, el) * 0.45);          // к подножию — в дымку
    vec3 near = mix(vec3(0.045, 0.035, 0.06), base * 0.35, smoothstep(h2, -0.01, el) * 0.7);
    // контровая кромка у хребта со стороны солнца
    near += vec3(1.2, 0.45, 0.15) * pow(sunside, 6.0) * smoothstep(px * 3.0, 0.0, abs(el - h2)) * 0.6;
    vec3 c = mix(far, near, a2);
    return vec4(c, max(a1, a2));
}
// перистые облака, подсвеченные закатом снизу
vec4 clouds(vec3 d) {
    if (d.z < 0.004) return vec4(0.0);
    vec2 uv = d.xy / (d.z + 0.06);
    vec2 q = vec2(uv.x * 0.8 + uv.y * 0.6, -uv.x * 0.6 + uv.y * 0.8) * vec2(0.55, 2.4);
    float n = fbm(q * 0.9 + vec2(4.0, 1.5));
    float m = fbm(uv * 0.35 + 9.0);
    float dens = smoothstep(0.50, 0.80, n * 0.75 + m * 0.45);
    dens *= smoothstep(0.004, 0.08, d.z) * (1.0 - 0.75 * smoothstep(0.35, 0.95, d.z));
    vec2 hz = normalize(d.xy + 1e-5);
    float sunward = pow(clamp(dot(hz, normalize(u_sun_dir.xy)) * 0.5 + 0.5, 0.0, 1.0), 2.5);
    vec3 lit = mix(vec3(0.30, 0.14, 0.24), vec3(2.2, 0.85, 0.38), sunward);
    lit = mix(lit, vec3(0.10, 0.08, 0.16), smoothstep(0.15, 0.7, d.z));   // выше — уже в тени
    lit *= 0.85 + 0.35 * fbm(q * 3.0);
    return vec4(lit, dens * 0.9);
}
float star_field(vec3 d, float px) {
    float N = 160.0;
    vec3 p = d * N;
    vec3 cell = floor(p);
    float acc = 0.0;
    for (int x = -1; x <= 1; x++)
    for (int y = -1; y <= 1; y++)
    for (int z = -1; z <= 1; z++) {
        vec3 c = cell + vec3(x, y, z);
        if (hash13(c) > 0.013) continue;
        vec3 sd = normalize(c + 0.15 + 0.7 * hash33(c));
        float r = length(d - sd) / px;
        float b = 0.25 + 0.9 * pow(hash13(c + 7.3), 5.0);   // ниже порога свечения: точки, не шары
        acc += b * exp(-r * r * 1.1);
    }
    return acc;
}
vec3 sky_color(vec3 d) {
    vec3 c = haze_color(d);
    float s = dot(d, u_sun_dir);
    c += vec3(40.0, 26.0, 14.0) * smoothstep(0.99955, 0.99975, s);
    return c;
}
const vec3 SUN_COL = vec3(2.6, 1.7, 1.05);
const vec3 ENGINE_COL = vec3(1.0, 0.52, 0.18);
"""

SKY_VS = """
#version 330
in vec2 in_pos;
out vec2 v_ndc;
void main() { v_ndc = in_pos; gl_Position = vec4(in_pos, 0.9999, 1.0); }
"""

SKY_FS = """
#version 330
in vec2 v_ndc;
out vec4 f_color;
uniform mat4 u_inv_vp;
uniform float u_px;          // угловой размер пикселя, рад
""" + COMMON + """
void main() {
    vec4 p = u_inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 d = normalize(p.xyz / p.w - u_cam);
    vec3 c = sky_color(d);
    vec4 cl = clouds(d);
    // звёзды проступают там, где небо уже тёмное и нет облаков
    float dark = smoothstep(0.22, 0.75, d.z);
    vec3 star_col = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.88, 0.75), hash13(floor(d * 160.0)));
    c += star_col * star_field(d, u_px * 1.2) * dark * (1.0 - cl.a) * 0.9;
    c = mix(c, cl.rgb, cl.a);
    vec4 m = mountains(d, u_px);
    c = mix(c, m.rgb, m.a);
    f_color = vec4(c, 1.0);
}
"""

# освещение для объектов и земли: солнце с тенью, небо, свет двигателя, дымка
LIGHTING = """
uniform sampler2D u_shadow;
uniform mat4 u_light_vp;
uniform vec3 u_engine_pos;
uniform float u_engine_power;
uniform float u_flash;
uniform vec3 u_flash_pos;
float g_extra_shadow = 1.0;      // земля кладёт сюда тень от дюн

float shadow_at(vec3 wp, vec3 n) {
    vec4 lp = u_light_vp * vec4(wp + n * 0.03, 1.0);
    vec3 p = lp.xyz / lp.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    float s = 0.0;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow, 0));
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            s += (texture(u_shadow, p.xy + vec2(x, y) * texel * 1.5).r + 0.0008 < p.z) ? 0.0 : 1.0;
    return s / 9.0;
}
vec3 point_light(vec3 wp, vec3 n, vec3 lp, vec3 col, float power) {
    vec3 L = lp - wp;
    float d2 = dot(L, L);
    return col * power * max(dot(n, normalize(L)) * 0.8 + 0.2, 0.0) / (1.0 + d2 * 0.6);
}
vec3 light_at(vec3 wp, vec3 n, vec3 albedo, float spec, float rough) {
    vec3 V = normalize(u_cam - wp);
    float sh = shadow_at(wp, n) * g_extra_shadow;
    float ndl = max(dot(n, u_sun_dir), 0.0);
    vec3 H = normalize(u_sun_dir + V);
    float sp = pow(max(dot(n, H), 0.0), mix(120.0, 12.0, rough)) * spec;
    vec3 sky_amb = mix(vec3(0.20, 0.13, 0.12), vec3(0.16, 0.22, 0.40), n.z * 0.5 + 0.5);
    vec3 c = albedo * (SUN_COL * ndl * sh + sky_amb) + SUN_COL * sp * sh;
    c += albedo * point_light(wp, n, u_engine_pos, ENGINE_COL, u_engine_power * 60.0);
    c += albedo * point_light(wp, n, u_flash_pos, vec3(1.0, 0.55, 0.2), u_flash * 160.0);
    // контровой свет от неба
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    c += rim * vec3(0.25, 0.22, 0.30) * 0.6;
    return c;
}
vec3 apply_fog(vec3 c, vec3 wp) {
    vec3 d = wp - u_cam;
    float dist = length(d);
    float f = 1.0 - exp(-dist * 0.00030);
    // дымка у земли чуть темнее неба у горизонта: так видна линия гор и даль не сливается в белое
    vec3 fogc = haze_color(normalize(vec3(d.xy, 0.0) + vec3(0, 0, 1e-4))) * 0.72;
    return mix(c, fogc, f);
}
"""

OBJECT_VS = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 u_model;
uniform mat4 u_vp;
out vec3 v_world;
out vec3 v_normal;
out vec3 v_local;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_local = in_pos;
    v_normal = mat3(u_model) * in_normal;
    gl_Position = u_vp * w;
}
"""

# u_kind: 0 — корпус ракеты (локальные координаты корпуса), 1 — однотонный материал,
# 2 — площадка с разметкой, 3 — сопло (накал при работе)
OBJECT_FS = """
#version 330
in vec3 v_world;
in vec3 v_normal;
in vec3 v_local;
out vec4 f_color;
uniform int u_kind;
uniform vec3 u_albedo;
uniform float u_heat;
uniform sampler2D u_text;    // надпись на корпусе, альфа-канал
uniform float u_text_aspect; // ширина / высота текстуры надписи
""" + COMMON + LIGHTING + """
const vec3 BURGUNDY = vec3(0.235, 0.018, 0.040);   // ~ #84182A в линейном пространстве
const vec3 LETTER = vec3(0.95, 0.74, 0.40);        // тёплое золото
const float TEXT_H = 0.25;                         // высота букв по окружности, м
const float TEXT_TOP = 1.62;                       // начало надписи по оси ракеты, м
float lettering(vec3 lp) {
    float ang = atan(lp.y, lp.x);
    float a = 0.0;
    for (int k = 0; k < 2; k++) {
        float a0 = -0.9 + float(k) * 3.14159265;
        float da = mod(ang - a0 + 3.14159265, 6.2831853) - 3.14159265;
        float t = 0.5 + da * 0.185 / TEXT_H;                  // поперёк букв: низ -> верх
        float s = (TEXT_TOP - lp.z) / (TEXT_H * u_text_aspect); // вдоль надписи сверху вниз
        if (t > 0.0 && t < 1.0 && s > 0.0 && s < 1.0)
            a = max(a, texture(u_text, vec2(s, 1.0 - t)).a);
    }
    return a;
}
void main() {
    vec3 n = normalize(v_normal);
    vec3 albedo = u_albedo;
    float spec = 0.35, rough = 0.4;
    vec3 emit = vec3(0.0);
    if (u_kind == 0) {
        float z = v_local.z;
        float r = length(v_local.xy);
        albedo = BURGUNDY;
        // лёгкий «бархат»: на скользящих углах ткань светлеет
        vec3 V = normalize(u_cam - v_world);
        float sheen = pow(1.0 - max(dot(n, V), 0.0), 2.5);
        albedo += vec3(0.20, 0.03, 0.05) * sheen;
        // надпись «Кисель в АйТи»
        float txt = (r < 0.19) ? lettering(v_local) : 0.0;
        albedo = mix(albedo, LETTER, txt);
        // нагар снизу, полосами вдоль корпуса
        float ang = atan(v_local.y, v_local.x);
        float streak = vnoise(vec2(ang * 9.0, z * 0.6));
        float soot = smoothstep(0.0, -2.2, z) * (0.45 + 0.45 * streak);
        albedo = mix(albedo, vec3(0.05, 0.035, 0.03), clamp(soot, 0.0, 0.85));
        // межступенчатый отсек сверху — чёрный с золотой кромкой
        albedo = mix(albedo, vec3(0.025), step(1.78, z));
        albedo = mix(albedo, LETTER * 0.8, (1.0 - smoothstep(0.0, 0.008, abs(z - 1.78) - 0.012)));
        // стыки панелей
        float seam = 1.0 - smoothstep(0.0, 0.012, abs(fract(z / 0.8) - 0.5) - 0.488);
        albedo *= 1.0 - 0.35 * seam * step(z, 1.70) * (1.0 - txt);
        spec = mix(0.55, 0.9, txt); rough = mix(0.32, 0.22, txt);
    } else if (u_kind == 2) {
        float r = length(v_local.xy);
        albedo = vec3(0.10, 0.10, 0.11) * (0.85 + 0.3 * vnoise(v_local.xy * 6.0));
        float paint = 0.0;
        paint += 1.0 - smoothstep(0.0, 0.03, abs(r - 1.82) - 0.07);
        vec2 p = v_local.xy;
        float xline = min(abs(p.x - p.y), abs(p.x + p.y)) / 1.4142;
        paint += (1.0 - smoothstep(0.0, 0.02, xline - 0.09)) * step(r, 1.3);
        albedo = mix(albedo, vec3(0.92, 0.92, 0.9), clamp(paint, 0.0, 1.0) * step(0.14, v_local.z));
        spec = 0.15; rough = 0.8;
    } else if (u_kind == 3) {
        albedo = vec3(0.12, 0.11, 0.10);
        spec = 0.7; rough = 0.3;
        float glow = smoothstep(-0.1, -0.42, v_local.z);
        emit = vec3(2.2, 0.7, 0.15) * glow * u_heat;
    }
    vec3 c = light_at(v_world, n, albedo, spec, rough) + emit;
    f_color = vec4(apply_fog(c, v_world), 1.0);
}
"""

# рельеф: одна функция и для геометрии (вершинный шейдер), и для освещения и теней (фрагментный).
# У площадки (до 55 м) земля ровная, как в физике; дальше дюны — только декорация.
TERRAIN = """
float dunes(vec2 p) {
    // гряды вытянуты поперёк ветра; только низкие октавы — высокие рисуют «ворс»
    vec2 q = vec2(p.x * 0.8 + p.y * 0.6, -p.x * 0.6 + p.y * 0.8) * vec2(1.0, 0.5);
    return vnoise(q * 0.006) * 10.0 + vnoise(q * 0.016 + 4.0) * 4.0 + vnoise(p * 0.04 + 3.0) * 0.9;
}
float terrain_k(vec2 p) {
    float r = length(p);
    return smoothstep(55.0, 170.0, r) * (1.0 - smoothstep(1900.0, 2900.0, r));
}
float terrain(vec2 p) { return (dunes(p) - 6.5) * terrain_k(p); }
"""

GROUND_VS = """
#version 330
in vec2 in_pos;
uniform mat4 u_vp;
uniform float u_disp;        // 1 — сетка рельефа, 0 — дальняя плоскость
uniform float u_zoff;
out vec3 v_world;
""" + COMMON + TERRAIN + """
void main() {
    v_world = vec3(in_pos, terrain(in_pos) * u_disp + u_zoff);
    gl_Position = u_vp * vec4(v_world, 1.0);
}
"""

GROUND_FS = """
#version 330
in vec3 v_world;
out vec4 f_color;
uniform vec4 u_shock;        // xy — центр, z — радиус ударной волны, w — сила
uniform vec3 u_scorch;       // xy — центр, z — радиус выжженного пятна
""" + COMMON + LIGHTING + TERRAIN + """
// мягкая тень от дюн: шаг к солнцу по высотному полю
float dune_shadow(vec3 P, float dist) {
    if (dist > 2500.0) return 1.0;
    float s = 1.0, t = 1.0;
    for (int i = 0; i < 16; i++) {
        vec3 q = P + u_sun_dir * t;
        float dh = q.z - terrain(q.xy);
        s = min(s, 9.0 * dh / t);
        if (s < 0.0) break;
        t *= 1.33;
    }
    return clamp(s, 0.0, 1.0);
}
void main() {
    vec2 p = v_world.xy;
    float r = length(p);
    float dist = length(v_world - u_cam);
    // нормаль по рельефу; шаг растёт с расстоянием, чтобы вдали не мерцало
    float e = clamp(dist * 0.004, 0.5, 12.0);
    vec3 nrm = normalize(vec3(terrain(p - vec2(e, 0)) - terrain(p + vec2(e, 0)),
                              terrain(p - vec2(0, e)) - terrain(p + vec2(0, e)), 2.0 * e));
    // вблизи — песчаная рябь
    float near = exp(-dist * 0.03) * smoothstep(15.5, 18.0, r);
    vec2 rq = vec2(p.x * 0.8 + p.y * 0.6, -p.x * 0.6 + p.y * 0.8);
    nrm = normalize(nrm + vec3(0.12 * cos(rq.x * 9.0 + vnoise(p * 0.7) * 6.0), 0.0, 0.0) * near);
    float flat_k = terrain_k(p) * smoothstep(6000.0, 400.0, dist);
    g_extra_shadow = mix(1.0, dune_shadow(v_world, dist), smoothstep(0.0, 0.05, terrain_k(p + u_sun_dir.xy * 60.0) + terrain_k(p)));
    // крупные пятна: светлый песок, тёмный щебень, охра — видны даже с 450 м
    float big = fbm(p * 0.0022 + 1.3);
    vec3 sand = mix(vec3(0.40, 0.33, 0.235), vec3(0.50, 0.415, 0.29), fbm(p * 0.02));
    vec3 gravel = vec3(0.17, 0.145, 0.115) * (0.8 + 0.4 * fbm(p * 0.05));
    vec3 col = mix(gravel, sand, smoothstep(0.35, 0.62, big));
    col = mix(col, vec3(0.50, 0.31, 0.19), smoothstep(0.58, 0.78, fbm(p * 0.0012 + 7.0)) * 0.55);  // охра
    // светлые гребни дюн, тёмные ложбины
    col *= 0.88 + 0.24 * smoothstep(-2.0, 6.0, terrain(p)) * flat_k;
    // редкие кусты: мелкие тёмные пятна с мягким краем, только вблизи
    vec2 cell = floor(p / 9.0);
    vec2 bc = (cell + 0.2 + 0.6 * vec2(hash12(cell), hash12(cell + 3.7))) * 9.0;
    float bsize = 0.5 + 0.9 * hash12(cell + 9.1);
    float bush = step(0.55, hash12(cell + 1.3)) * smoothstep(bsize, bsize * 0.3, length(p - bc));
    bush *= smoothstep(30.0, 45.0, r) * smoothstep(900.0, 250.0, dist);
    col = mix(col, vec3(0.09, 0.10, 0.055), bush * 0.85);
    float fine = vnoise(p * 1.7) * 0.5 + vnoise(p * 7.0) * 0.5;
    col *= mix(1.0, 0.88 + 0.22 * fine, exp(-dist * 0.012));
    // дорога к площадке: масштаб и направление
    float road = (1.0 - smoothstep(3.0, 3.3, abs(p.y + 0.02 * p.x))) * step(14.0, p.x);
    col = mix(col, vec3(0.16, 0.16, 0.17), road);
    col = mix(col, vec3(0.75, 0.7, 0.5), road * (1.0 - smoothstep(0.08, 0.12, abs(p.y + 0.02 * p.x)))
              * step(0.5, fract(p.x / 12.0)));
    // бетонная площадка 15 м с плитами и разметкой; настоящая цель — круг 2 м в центре
    float apron = 1.0 - smoothstep(15.0, 15.4, r);
    vec3 conc = vec3(0.30, 0.30, 0.31) * (0.88 + 0.12 * vnoise(p * 2.3));
    vec2 g = abs(fract(p / 5.0) - 0.5);
    conc *= 1.0 - 0.35 * smoothstep(0.485, 0.5, max(g.x, g.y));
    conc = mix(conc, vec3(0.85, 0.62, 0.12), (1.0 - smoothstep(0.0, 0.04, abs(r - 13.5) - 0.18)));
    conc = mix(conc, vec3(0.8), (1.0 - smoothstep(0.0, 0.03, abs(r - 6.0) - 0.06)) * 0.6);
    // копоть вокруг центра
    conc *= mix(0.45, 1.0, smoothstep(1.5, 7.0, r + 1.5 * vnoise(p * 0.8)));
    col = mix(col, conc, apron);
    // выжженное пятно после взрыва
    if (u_scorch.z > 0.0) {
        float sr = length(p - u_scorch.xy) / u_scorch.z;
        float burn = smoothstep(1.0, 0.25, sr + 0.25 * vnoise(p * 1.2));
        col *= 1.0 - 0.85 * burn;
    }
    vec3 c = light_at(v_world, nrm, col, 0.08, 0.9);
    // ударная волна: яркое пылевое кольцо, бегущее по земле
    if (u_shock.w > 0.0) {
        float d = length(p - u_shock.xy) - u_shock.z;
        float ring = exp(-d * d / (0.6 + 0.08 * u_shock.z)) * u_shock.w;
        c += vec3(2.4, 1.2, 0.5) * ring * (0.7 + 0.6 * vnoise(p * 2.0));
        c *= 1.0 - 0.35 * exp(-(d + 2.0) * (d + 2.0) / 3.0) * u_shock.w;
    }
    f_color = vec4(apply_fog(c, v_world), 1.0);
}
"""

SHADOW_VS = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 u_model;
uniform mat4 u_light_vp;
void main() { gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0); }
"""
SHADOW_FS = """
#version 330
void main() {}
"""

PLUME_VS = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
in float in_u;
uniform mat4 u_model;
uniform mat4 u_vp;
out vec3 v_world;
out vec3 v_normal;
out float v_u;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_u = in_u;
    gl_Position = u_vp * w;
}
"""

PLUME_FS = """
#version 330
in vec3 v_world;
in vec3 v_normal;
in float v_u;
out vec4 f_color;
uniform float u_power;
uniform float u_time;
uniform float u_len;
uniform float u_core;
""" + COMMON + """
void main() {
    vec3 V = normalize(u_cam - v_world);
    float facing = abs(dot(normalize(v_normal), V));
    float u = clamp(v_u, 0.0, 1.0);      // интерполяция даёт 1+eps, а pow от отрицательного — NaN
    float body = pow(facing, 1.6);
    float fade = pow(1.0 - u, 1.6) * smoothstep(0.0, 0.04, u + 0.01);
    // скачки уплотнения у среза сопла
    float diamonds = 1.0 + 0.9 * pow(abs(sin(u * u_len * 4.2)), 10.0) * (1.0 - smoothstep(0.0, 0.5, u));
    float flick = 0.75 + 0.5 * vnoise(vec2(u * 9.0 - u_time * 41.0, u_time * 13.0 + v_world.x));
    vec3 hot = mix(vec3(2.4, 2.2, 2.6), vec3(3.2, 2.6, 1.6), u_core);
    vec3 mid = vec3(3.0, 1.25, 0.35);
    vec3 cool = vec3(1.1, 0.22, 0.04);
    vec3 c = mix(hot, mid, smoothstep(0.0, 0.22, u));
    c = mix(c, cool, smoothstep(0.25, 1.0, u));
    float I = u_power * body * fade * diamonds * flick;
    f_color = vec4(c * I, 0.0);      // премультиплицированный альфа = 0: чистое сложение
}
"""

SPRITE_VS = """
#version 330
in vec2 in_corner;
in vec3 i_pos;
in float i_size;
in vec4 i_color;
in float i_seed;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec2 v_uv;
out vec4 v_color;
out float v_seed;
void main() {
    vec4 vp = u_view * vec4(i_pos, 1.0);
    vp.xy += in_corner * i_size;
    v_uv = in_corner;
    v_color = i_color;
    v_seed = i_seed;
    gl_Position = u_proj * vp;
}
"""

SPRITE_FS = """
#version 330
in vec2 v_uv;
in vec4 v_color;
in float v_seed;
out vec4 f_color;
""" + COMMON + """
void main() {
    float r = length(v_uv);
    if (r > 1.0) discard;
    float a = 1.0 - smoothstep(0.0, 1.0, r);
    if (v_color.a > 0.0) {
        // дым: клубящийся край
        float n = vnoise(v_uv * 2.5 + v_seed * 37.0) * 0.6 + vnoise(v_uv * 6.0 + v_seed * 11.0) * 0.4;
        a *= smoothstep(0.15, 0.75, n + 0.45 * (1.0 - r));
        f_color = vec4(v_color.rgb * v_color.a * a, v_color.a * a);   // премультипликация
    } else {
        // огонь: рваный край, чтобы крупные клубы не выглядели гладкими шарами
        float n = vnoise(v_uv * 3.0 + v_seed * 29.0) * 0.65 + vnoise(v_uv * 7.0 + v_seed * 13.0) * 0.35;
        a = a * a * (0.45 + 1.1 * n);
        // альфа < 0 — огонь с перекрытием, 0 — чистое свечение (искры, огни)
        f_color = vec4(v_color.rgb * a, clamp(-v_color.a * a * 1.6, 0.0, 1.0));
    }
}
"""

RIBBON_VS = """
#version 330
in vec3 in_pos;
in vec4 in_color;
uniform mat4 u_vp;
out vec4 v_color;
void main() { v_color = in_color; gl_Position = u_vp * vec4(in_pos, 1.0); }
"""
RIBBON_FS = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() { f_color = vec4(v_color.rgb * v_color.a, 0.0); }
"""

QUAD_VS = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

BRIGHT_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform float u_threshold;
void main() {
    vec2 t = 1.0 / vec2(textureSize(u_tex, 0));
    vec3 c = (texture(u_tex, v_uv + t * vec2(-1, -1)).rgb + texture(u_tex, v_uv + t * vec2(1, -1)).rgb +
              texture(u_tex, v_uv + t * vec2(-1, 1)).rgb + texture(u_tex, v_uv + t * vec2(1, 1)).rgb) * 0.25;
    if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0);   // страховка: не дать NaN расползтись свечением
    float l = max(c.r, max(c.g, c.b));
    float k = max(l - u_threshold, 0.0) / max(l, 1e-4);
    f_color = vec4(min(c * k, vec3(60.0)), 1.0);
}
"""

DOWN_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
void main() {
    vec2 t = 1.0 / vec2(textureSize(u_tex, 0));
    vec3 c = texture(u_tex, v_uv).rgb * 0.25;
    c += (texture(u_tex, v_uv + t * vec2(-1, -1)).rgb + texture(u_tex, v_uv + t * vec2(1, -1)).rgb +
          texture(u_tex, v_uv + t * vec2(-1, 1)).rgb + texture(u_tex, v_uv + t * vec2(1, 1)).rgb) * 0.125;
    c += (texture(u_tex, v_uv + t * vec2(-2, 0)).rgb + texture(u_tex, v_uv + t * vec2(2, 0)).rgb +
          texture(u_tex, v_uv + t * vec2(0, -2)).rgb + texture(u_tex, v_uv + t * vec2(0, 2)).rgb) * 0.0625;
    f_color = vec4(c, 1.0);
}
"""

UP_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;      // меньший уровень
uniform sampler2D u_base;     // текущий уровень
uniform float u_mix;
void main() {
    vec2 t = 1.0 / vec2(textureSize(u_tex, 0));
    vec3 c = texture(u_tex, v_uv).rgb * 4.0;
    c += (texture(u_tex, v_uv + t * vec2(-1, 0)).rgb + texture(u_tex, v_uv + t * vec2(1, 0)).rgb +
          texture(u_tex, v_uv + t * vec2(0, -1)).rgb + texture(u_tex, v_uv + t * vec2(0, 1)).rgb) * 2.0;
    c += (texture(u_tex, v_uv + t * vec2(-1, -1)).rgb + texture(u_tex, v_uv + t * vec2(1, -1)).rgb +
          texture(u_tex, v_uv + t * vec2(-1, 1)).rgb + texture(u_tex, v_uv + t * vec2(1, 1)).rgb);
    c /= 16.0;
    f_color = vec4(texture(u_base, v_uv).rgb + c * u_mix, 1.0);
}
"""

FINAL_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_exposure;
uniform float u_bloom_k;
uniform float u_fade;
uniform vec2 u_blur_c;       // центр радиального размытия (экран ракеты)
uniform float u_blur;        // сила размытия от скорости
uniform float u_streak;      // анаморфный блик
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float h(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 scene_at(vec2 uv, float ca, vec2 cc) {
    // лёгкая хроматическая аберрация к краям
    return vec3(texture(u_scene, uv - cc * ca).r, texture(u_scene, uv).g, texture(u_scene, uv + cc * ca).b);
}
void main() {
    vec2 uv = v_uv;
    vec2 cc = uv - 0.5;
    float ca = 0.0018 * dot(cc, cc) * 4.0;
    vec3 col = scene_at(uv, ca, cc);
    // радиальное размытие от скорости: ракета в центре резкая, мир вокруг тянется к краям
    if (u_blur > 0.0) {
        vec3 acc = col;
        vec2 dir = (u_blur_c - uv) * u_blur;
        float k = smoothstep(0.02, 0.25, length((uv - u_blur_c) * vec2(1.78, 1.0)));
        for (int i = 1; i <= 10; i++) acc += scene_at(uv + dir * k * float(i) / 10.0, ca, cc);
        col = acc / 11.0;
    }
    col += texture(u_bloom, uv).rgb * u_bloom_k;
    // анаморфный блик: яркое тянется горизонтальной полосой
    vec3 streak = vec3(0.0);
    for (int i = 1; i <= 24; i++) {
        float o = float(i) * 0.007;
        float w = exp(-float(i) * 0.14);
        streak += (texture(u_bloom, uv + vec2(o, 0.0)).rgb + texture(u_bloom, uv - vec2(o, 0.0)).rgb) * w;
    }
    col += streak * vec3(0.55, 0.72, 1.25) * u_streak;
    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    // цветокоррекция: тени в холодную бирюзу, света в тёплое
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col *= mix(vec3(0.90, 1.0, 1.10), vec3(1.06, 1.0, 0.92), smoothstep(0.03, 1.2, lum));
    col = aces(col * u_exposure);
    col = pow(col, vec3(1.0 / 2.2));
    col *= 1.0 - 0.38 * smoothstep(0.35, 0.9, length(cc * vec2(1.2, 1.0)));
    // без зерна: оно меняет каждый пиксель каждого кадра, и GIF перестаёт сжиматься
    // статичный дизеринг против полос на градиенте неба
    col += (h(uv * 913.0) - 0.5) * 0.006;
    col *= u_fade;
    f_color = vec4(col, 1.0);
}
"""
