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
// закатное небо без солнечного диска — им же красится дымка
vec3 haze_color(vec3 d) {
    float y = d.z;
    vec3 zenith = vec3(0.025, 0.045, 0.14);
    vec3 mid = vec3(0.16, 0.17, 0.34);
    vec3 low = vec3(0.62, 0.30, 0.30);
    vec3 horizon = vec3(1.35, 0.52, 0.20);
    vec3 c = mix(horizon, low, smoothstep(0.0, 0.07, y));
    c = mix(c, mid, smoothstep(0.05, 0.25, y));
    c = mix(c, zenith, smoothstep(0.2, 0.8, y));
    c = mix(c, horizon * 0.5, smoothstep(0.0, -0.15, y));
    float s = max(dot(d, u_sun_dir), 0.0);
    c += vec3(1.6, 0.65, 0.22) * pow(s, 5.0) * 0.6 * (1.0 - smoothstep(0.0, 0.6, y));
    c += vec3(2.6, 1.2, 0.45) * pow(s, 40.0) * 1.1;
    return c;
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
""" + COMMON + """
void main() {
    vec4 p = u_inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 d = normalize(p.xyz / p.w - u_cam);
    vec3 c = sky_color(d);
    // редкие звёзды в зените
    vec2 g = d.xy / max(d.z, 0.05) * 220.0;
    float star = step(0.9965, hash12(floor(g))) * smoothstep(0.35, 0.9, d.z);
    c += vec3(star) * 0.9;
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
    float sh = shadow_at(wp, n);
    float ndl = max(dot(n, u_sun_dir), 0.0);
    vec3 H = normalize(u_sun_dir + V);
    float sp = pow(max(dot(n, H), 0.0), mix(120.0, 12.0, rough)) * spec;
    vec3 sky_amb = mix(vec3(0.20, 0.13, 0.12), vec3(0.16, 0.22, 0.40), n.z * 0.5 + 0.5);
    vec3 c = albedo * (SUN_COL * ndl * sh + sky_amb) + SUN_COL * sp * sh;
    c += albedo * point_light(wp, n, u_engine_pos, ENGINE_COL, u_engine_power * 60.0);
    c += albedo * point_light(wp, n, u_flash_pos, vec3(1.0, 0.6, 0.25), u_flash * 400.0);
    // контровой свет от неба
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    c += rim * vec3(0.25, 0.22, 0.30) * 0.6;
    return c;
}
vec3 apply_fog(vec3 c, vec3 wp) {
    vec3 d = wp - u_cam;
    float dist = length(d);
    float f = 1.0 - exp(-dist * 0.00042);
    return mix(c, haze_color(normalize(vec3(d.xy, max(d.z, 0.0) + 0.02 * dist))), f);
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
""" + COMMON + LIGHTING + """
void main() {
    vec3 n = normalize(v_normal);
    vec3 albedo = u_albedo;
    float spec = 0.35, rough = 0.4;
    vec3 emit = vec3(0.0);
    if (u_kind == 0) {
        float z = v_local.z;
        albedo = vec3(0.86, 0.87, 0.88);
        // нагар снизу, полосами вдоль корпуса
        float ang = atan(v_local.y, v_local.x);
        float streak = vnoise(vec2(ang * 9.0, z * 0.6));
        float soot = smoothstep(0.2, -2.2, z) * (0.55 + 0.45 * streak);
        albedo = mix(albedo, vec3(0.16, 0.13, 0.11), clamp(soot, 0.0, 0.92));
        // межступенчатый отсек сверху — чёрный
        albedo = mix(albedo, vec3(0.05), step(1.78, z));
        // стыки панелей
        float seam = 1.0 - smoothstep(0.0, 0.012, abs(fract(z / 0.8) - 0.5) - 0.488);
        albedo *= 1.0 - 0.25 * seam * step(z, 1.78);
        // полоса и надпись-заглушка
        albedo = mix(albedo, vec3(0.05, 0.08, 0.18), step(0.9, z) * step(z, 1.05));
        spec = 0.5; rough = 0.35;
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

GROUND_VS = """
#version 330
in vec2 in_pos;
uniform mat4 u_vp;
out vec3 v_world;
void main() { v_world = vec3(in_pos, 0.0); gl_Position = u_vp * vec4(v_world, 1.0); }
"""

GROUND_FS = """
#version 330
in vec3 v_world;
out vec4 f_color;
""" + COMMON + LIGHTING + """
void main() {
    vec2 p = v_world.xy;
    float r = length(p);
    float dist = length(v_world - u_cam);
    // высохшее озеро: крупные пятна, мелкая текстура, трещины вблизи
    float n = fbm(p * 0.004) * 0.6 + fbm(p * 0.05) * 0.4;
    vec3 col = mix(vec3(0.30, 0.23, 0.18), vec3(0.50, 0.41, 0.32), n);
    // кусты и камни — точки, по которым видно скорость падения
    float bush = smoothstep(0.80, 0.86, vnoise(p * 0.35) * 0.6 + vnoise(p * 1.3) * 0.4);
    col = mix(col, vec3(0.10, 0.09, 0.07), bush * 0.8 * smoothstep(20.0, 30.0, r));
    // русла: тёмные извилистые полосы
    float river = abs(fbm(p * 0.0025 + 3.0) - 0.5);
    col *= 0.75 + 0.25 * smoothstep(0.0, 0.03, river);
    float fine = vnoise(p * 1.7) * 0.5 + vnoise(p * 7.0) * 0.5;
    col *= mix(1.0, 0.86 + 0.24 * fine, exp(-dist * 0.01));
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
    vec3 c = light_at(v_world, vec3(0, 0, 1), col, 0.08, 0.9);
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
        a = a * a;
        f_color = vec4(v_color.rgb * a, 0.0);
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
uniform float u_time;
uniform float u_fade;
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float h(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    vec2 uv = v_uv;
    vec2 cc = uv - 0.5;
    // лёгкая хроматическая аберрация к краям
    float ca = 0.0018 * dot(cc, cc) * 4.0;
    vec3 col;
    col.r = texture(u_scene, uv - cc * ca).r;
    col.g = texture(u_scene, uv).g;
    col.b = texture(u_scene, uv + cc * ca).b;
    col += texture(u_bloom, uv).rgb * u_bloom_k;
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
