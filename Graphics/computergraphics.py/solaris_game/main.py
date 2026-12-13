import json
import math
from pathlib import Path
import random
import glm
import glfw
from OpenGL.GL import *

from entities import (
    ARENA_LIMIT,
    PALETTE_BOXES,
    PALETTE_STARS,
    STAR_RADIUS,
    LaserBolt,
    Particle,
    PlayerShip,
    Shockwave,
    WarpGate,
    apply_central_gravity,
    build_starfield,
    create_orbital_planets,
    get_level_theme,
    load_top_results,
    save_run_result,
    spawn_enemy_drone,
    spawn_flying_money,
    spawn_orbiting_asteroid,
    spawn_pop_creature,
)
from hud import HudRenderer
from mesh_utils import (
    compile_program,
    create_crystal_mesh,
    create_cube_mesh,
    create_sphere_mesh,
    create_torus_mesh,
    load_obj_or_torus,
    load_texture_2d,
)
from sound_fx import SoundManager


BASE_DIR = Path(__file__).resolve().parent
SHADER_DIR = BASE_DIR / "shaders"
HANGAR_SAVE_PATH = BASE_DIR / "hangar_save.json"

BOSS_EXPLOSION_DURATION = 5.5

UPGRADED_LIT_VS = """#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoords;

out vec3 FragPos;
out vec3 Normal;
out vec2 TexCoords;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    FragPos = worldPos.xyz;
    Normal = mat3(model) * aNormal;
    TexCoords = aTexCoords;
    gl_Position = projection * view * worldPos;
}
"""

UPGRADED_LIT_FS = """#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoords;

out vec4 FragColor;

uniform sampler2D diffuseMap;
uniform sampler2D specularMap;
uniform vec3 lightPos;
uniform vec3 lightColor;
uniform vec3 shipLightPos;
uniform vec3 shipLightColor;
uniform vec3 viewPos;
uniform vec3 uTint;
uniform float uShininess;
uniform float uEmissive;
uniform float uHitFlash;

void main()
{
    vec3 norm = normalize(Normal);
    vec3 viewDir = normalize(viewPos - FragPos);

    vec3 texDiff = texture(diffuseMap, TexCoords).rgb;
    vec3 texSpec = texture(specularMap, TexCoords).rgb;
    vec3 baseAlbedo = mix(vec3(0.90), texDiff, 0.70) * uTint;

    vec3 toStar = lightPos - FragPos;
    float starDist = length(toStar);
    vec3 starDir = toStar / max(starDist, 0.001);
    float starAtten = 1.0 / (1.0 + 0.0045 * starDist + 0.00025 * starDist * starDist);
    float diffStar = max(dot(norm, starDir), 0.0);
    vec3 halfStar = normalize(starDir + viewDir);
    float specStar = pow(max(dot(norm, halfStar), 0.0), max(12.0, uShininess));

    vec3 toShip = shipLightPos - FragPos;
    float shipDist = length(toShip);
    vec3 shipDir = toShip / max(shipDist, 0.001);
    float shipAtten = 1.0 / (1.0 + 0.022 * shipDist + 0.0014 * shipDist * shipDist);
    float diffShip = max(dot(norm, shipDir), 0.0) * 0.70;

    float fresnel = pow(1.0 - max(dot(norm, viewDir), 0.0), 2.5);

    vec3 ambient = (0.18 + uEmissive * 0.62) * baseAlbedo;
    vec3 diffuse = (diffStar * lightColor * starAtten + diffShip * shipLightColor * shipAtten) * baseAlbedo;
    vec3 specular = specStar * lightColor * starAtten * (0.42 + 0.72 * texSpec);
    vec3 rim = fresnel * mix(uTint, shipLightColor, 0.52) * (0.38 + uEmissive * 0.42);

    vec3 color = ambient + diffuse + specular + rim;
    if (uHitFlash > 0.001) {
        color = mix(color, vec3(1.0, 0.22, 0.36), clamp(uHitFlash * 0.60, 0.0, 0.60));
    }

    FragColor = vec4(color, 1.0);
}
"""

UPGRADED_UNLIT_VS = """#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoords;

out vec3 vLocalPos;
out vec3 vNormal;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    vLocalPos = aPos;
    vNormal = normalize(mat3(model) * aNormal);
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
"""

UPGRADED_UNLIT_FS = """#version 330 core
in vec3 vLocalPos;
in vec3 vNormal;

out vec4 FragColor;

uniform vec4 uColor;
uniform int uMode;
uniform float uTime;

void main()
{
    if (uMode == 2) {
        vec3 d = normalize(vLocalPos);
        float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        float swirl = 0.5 + 0.5 * sin(d.x * 5.0 + d.z * 4.0 + uTime * 0.35);
        vec3 zenith = vec3(0.02, 0.015, 0.075);
        vec3 horizon = uColor.rgb * (0.22 + 0.10 * swirl) + vec3(0.05, 0.03, 0.12);
        float band = exp(-pow((h - 0.48) * 4.5, 2.0));
        vec3 skyCol = mix(zenith, horizon, clamp(band * 0.82 + (1.0 - h) * 0.28, 0.0, 1.0));
        FragColor = vec4(skyCol, 1.0);
        return;
    }

    if (uMode == 1) {
        float pulse = 0.86 + 0.14 * sin(uTime * 4.2 + vLocalPos.x * 5.5 + vLocalPos.y * 4.5);
        float edgeGlow = pow(1.0 - abs(vNormal.z), 1.45);
        vec3 core = mix(uColor.rgb * 1.32, vec3(1.0, 0.97, 0.84), 0.38);
        vec3 col = mix(core * pulse, uColor.rgb * 1.52, edgeGlow * 0.62);
        FragColor = vec4(col, uColor.a);
        return;
    }

    if (uMode == 3) {
        float twinkle = 0.70 + 0.30 * sin(uTime * 5.2 + vLocalPos.x * 19.0 + vLocalPos.z * 23.0);
        FragColor = vec4(uColor.rgb * twinkle, uColor.a);
        return;
    }

    FragColor = uColor;
}
"""

DIFFICULTY_CONFIGS = {
    "EASY": {
        "enemy_speed_mult": 1.18,
        "fire_rate_mult": 1.20,
        "damage_mult": 1.15,
        "hp_mult": 1.25,
        "bonus_lives": 0,
        "score_mult": 0.95,
        "coin_mult": 0.95,
        "quota_mult": 1.35,
    },
    "MEDIUM": {
        "enemy_speed_mult": 1.48,
        "fire_rate_mult": 1.55,
        "damage_mult": 1.45,
        "hp_mult": 1.55,
        "bonus_lives": 0,
        "score_mult": 1.15,
        "coin_mult": 1.10,
        "quota_mult": 1.70,
    },
    "HARD": {
        "enemy_speed_mult": 1.90,
        "fire_rate_mult": 2.05,
        "damage_mult": 1.90,
        "hp_mult": 2.05,
        "bonus_lives": 0,
        "score_mult": 1.60,
        "coin_mult": 1.35,
        "quota_mult": 2.10,
    },
}
DIFFICULTY_ORDER = ["EASY", "MEDIUM", "HARD"]

SHIP_CATALOG = [
    {
        "id": "vanguard",
        "name": "VANGUARD MK-I",
        "exclusive": False,
        "cost": 0,
        "fire_power": 4,
        "speed_rating": 5,
        "hull_style": "TWIN PRONG INTERCEPTOR",
        "wing_span": 3.15,
        "prong_len": 1.18,
        "fuselage_scale": glm.vec3(0.56, 0.30, 1.95),
        "primary": glm.vec3(0.95, 0.98, 1.00),
        "trim": glm.vec3(1.00, 0.30, 0.76),
        "accent": glm.vec3(0.25, 0.96, 1.00),
    },
    {
        "id": "aegis",
        "name": "AEGIS CRUISER",
        "exclusive": False,
        "cost": 0,
        "fire_power": 5,
        "speed_rating": 4,
        "hull_style": "BROAD WING STRIKER",
        "wing_span": 3.70,
        "prong_len": 0.95,
        "fuselage_scale": glm.vec3(0.68, 0.34, 2.05),
        "primary": glm.vec3(0.76, 0.88, 1.00),
        "trim": glm.vec3(0.24, 0.95, 0.72),
        "accent": glm.vec3(1.00, 0.78, 0.24),
    },
    {
        "id": "valkyrie",
        "name": "VALKYRIE X1",
        "exclusive": True,
        "cost": 450,
        "fire_power": 7,
        "speed_rating": 8,
        "hull_style": "SWEPT RAZOR FANG",
        "wing_span": 3.45,
        "prong_len": 1.48,
        "fuselage_scale": glm.vec3(0.54, 0.28, 2.25),
        "primary": glm.vec3(1.00, 0.86, 0.32),
        "trim": glm.vec3(1.00, 0.28, 0.68),
        "accent": glm.vec3(0.25, 1.00, 0.82),
    },
    {
        "id": "hyperion",
        "name": "HYPERION NOVA",
        "exclusive": True,
        "cost": 900,
        "fire_power": 9,
        "speed_rating": 9,
        "hull_style": "DUAL LANCE PHANTOM",
        "wing_span": 3.95,
        "prong_len": 1.65,
        "fuselage_scale": glm.vec3(0.62, 0.32, 2.38),
        "primary": glm.vec3(0.32, 0.96, 1.00),
        "trim": glm.vec3(0.95, 0.42, 1.00),
        "accent": glm.vec3(1.00, 0.90, 0.26),
    },
    {
        "id": "solaris_prime",
        "name": "SOLARIS PRIME",
        "exclusive": True,
        "cost": 1500,
        "fire_power": 10,
        "speed_rating": 10,
        "hull_style": "APEX STAR SOVEREIGN",
        "wing_span": 4.25,
        "prong_len": 1.82,
        "fuselage_scale": glm.vec3(0.68, 0.36, 2.52),
        "primary": glm.vec3(1.00, 0.94, 0.52),
        "trim": glm.vec3(1.00, 0.24, 0.56),
        "accent": glm.vec3(0.28, 1.00, 0.68),
    },
]

SHIP_BY_ID = {s["id"]: s for s in SHIP_CATALOG}

VIVID_PALETTE = [
    glm.vec3(0.18, 0.96, 1.00),
    glm.vec3(1.00, 0.26, 0.78),
    glm.vec3(0.26, 1.00, 0.64),
    glm.vec3(1.00, 0.84, 0.20),
    glm.vec3(0.76, 0.36, 1.00),
    glm.vec3(1.00, 0.44, 0.18),
]

AXIS_X = glm.vec3(1.0, 0.0, 0.0)
AXIS_Y = glm.vec3(0.0, 1.0, 0.0)
AXIS_Z = glm.vec3(0.0, 0.0, 1.0)
ORIGIN_ZERO = glm.vec3(0.0, 0.0, 0.0)
MAT4_IDENTITY = glm.mat4(1.0)


class ShaderCache:
    def __init__(self, prog: int):
        self.prog = prog
        self._locs: dict[str, int] = {}

    def _loc(self, name: str) -> int:
        loc = self._locs.get(name)
        if loc is None:
            loc = glGetUniformLocation(self.prog, name)
            self._locs[name] = loc
        return loc

    def mat4(self, name: str, mat: glm.mat4):
        loc = self._loc(name)
        if loc != -1:
            glUniformMatrix4fv(loc, 1, GL_FALSE, glm.value_ptr(mat))

    def vec3(self, name: str, vec: glm.vec3):
        loc = self._loc(name)
        if loc != -1:
            glUniform3f(loc, vec.x, vec.y, vec.z)

    def vec4(self, name: str, vec: glm.vec4):
        loc = self._loc(name)
        if loc != -1:
            glUniform4f(loc, vec.x, vec.y, vec.z, vec.w)

    def float(self, name: str, val: float):
        loc = self._loc(name)
        if loc != -1:
            glUniform1f(loc, val)

    def int(self, name: str, val: int):
        loc = self._loc(name)
        if loc != -1:
            glUniform1i(loc, val)


def _compile_shader_pair(vs_src: str, fs_src: str) -> int:
    vs = glCreateShader(GL_VERTEX_SHADER)
    glShaderSource(vs, vs_src)
    glCompileShader(vs)
    if not glGetShaderiv(vs, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(vs).decode("utf-8", errors="replace"))

    fs = glCreateShader(GL_FRAGMENT_SHADER)
    glShaderSource(fs, fs_src)
    glCompileShader(fs)
    if not glGetShaderiv(fs, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(fs).decode("utf-8", errors="replace"))

    prog = glCreateProgram()
    glAttachShader(prog, vs)
    glAttachShader(prog, fs)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(prog).decode("utf-8", errors="replace"))

    glDeleteShader(vs)
    glDeleteShader(fs)
    return prog


def load_hangar_state() -> tuple[int, str, set[str], str]:
    default_unlocked = {"vanguard", "aegis"}
    if not HANGAR_SAVE_PATH.exists():
        return 150, "vanguard", default_unlocked, "HARD"
    try:
        data = json.loads(HANGAR_SAVE_PATH.read_text(encoding="utf-8"))
        coins = max(0, int(data.get("coins", 150)))
        unlocked = set(data.get("unlocked", list(default_unlocked)))
        unlocked.update(default_unlocked)
        selected = data.get("selected_ship", "vanguard")
        if selected not in SHIP_BY_ID or selected not in unlocked:
            selected = "vanguard"
        diff = str(data.get("difficulty", "HARD")).upper()
        if diff not in DIFFICULTY_CONFIGS:
            diff = "HARD"
        return coins, selected, unlocked, diff
    except Exception:
        return 150, "vanguard", default_unlocked, "HARD"


def save_hangar_state(coins: int, selected_ship: str, unlocked: set[str], difficulty: str = "HARD"):
    try:
        payload = {
            "coins": max(0, int(coins)),
            "selected_ship": selected_ship,
            "unlocked": sorted(unlocked),
            "difficulty": difficulty if difficulty in DIFFICULTY_CONFIGS else "HARD",
        }
        HANGAR_SAVE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def is_boss_sector(lvl: int) -> bool:
    return lvl % 3 == 0


def compute_level_quota(lvl: int, quota_mult: float = 1.0, two_players: bool = False) -> int:
    player_scale = 1.25 if two_players else 1.0
    if is_boss_sector(lvl):
        return max(32, int(round((32 + lvl * 10) * quota_mult * player_scale)))
    return max(38, int(round((38 + lvl * 16) * quota_mult * player_scale)))


def find_resources_dir() -> Path:
    for parent in [BASE_DIR, *BASE_DIR.parents]:
        candidate = parent / "resources"
        if candidate.exists():
            return candidate
    return BASE_DIR / "resources"


def river_spine_point(t: float, origin: glm.vec3, fwd: glm.vec3, right: glm.vec3) -> glm.vec3:
    distance = t * 105.0
    curve_x = math.sin(t * math.pi * 1.75) * 26.0
    curve_y = (math.cos(t * math.pi * 1.35) - 1.0) * 8.5 + t * 7.0
    return origin + fwd * distance + right * curve_x + glm.vec3(0.0, curve_y, 0.0)


def build_star_river(count: int = 200):
    river_stars = []
    for _ in range(count):
        u = random.uniform(0.0, 1.0)
        lat_off = max(-1.0, min(1.0, random.gauss(0.0, 0.45))) * random.uniform(2.2, 12.5)
        vert_off = random.gauss(0.0, 1.8)
        river_stars.append({
            "u": u,
            "lat": lat_off,
            "vert": vert_off,
            "speed": random.uniform(0.36, 0.68),
            "size": random.uniform(0.34, 0.82) * (1.25 - 0.5 * u),
            "color": random.choice(VIVID_PALETTE),
        })
    return river_stars


def get_backdrop_palette(level: int, base_theme: dict) -> dict:
    if is_boss_sector(level):
        return {"sky": glm.vec3(1.00, 0.22, 0.56)}
    p = VIVID_PALETTE[(level - 1) % len(VIVID_PALETTE)]
    return {"sky": glm.mix(base_theme["accent"], p, 0.76)}


def spawn_dreadnought_boss(level: int, speed_mult: float = 1.0, hp_mult: float = 1.0, two_players: bool = False):
    coop_hp = 1.45 if two_players else 1.0
    max_hp = int(round((185 + level * 68) * hp_mult * coop_hp))
    return {
        "pos": glm.vec3(0.0, 2.5, -28.0),
        "vel": glm.vec3(12.2 * speed_mult, 0.0, 0.0),
        "hp": max_hp,
        "max_hp": max_hp,
        "spin": 0.0,
        "fire_timer": 0.55,
        "deploy_timer": 2.1,
        "color": glm.vec3(1.00, 0.22, 0.48),
        "ring_col": glm.vec3(1.00, 0.88, 0.24),
    }


def spawn_raider_ships(lvl: int, difficulty: str = "HARD", hp_mult: float = 1.0, two_players: bool = False):
    diff_bonus = 4 if difficulty == "HARD" else (2 if difficulty == "MEDIUM" else 1)
    coop_bonus = 2 if two_players else 0
    count = max(5, min(14, 6 + (lvl - 1) + diff_bonus + coop_bonus))
    raiders = []
    for i in range(count):
        ang = i * (math.tau / count) + random.uniform(-0.25, 0.25)
        rad = random.uniform(18.0, 34.0)
        raiders.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-2.4, 3.4), math.sin(ang) * rad),
            "vel": glm.vec3(0.0, 0.0, 0.0),
            "hp": max(3, int(round((3 + lvl // 2) * hp_mult))),
            "fire_timer": random.uniform(0.55, 1.35),
            "strafe_sign": -1.0 if i % 2 == 0 else 1.0,
            "strafe_timer": random.uniform(0.75, 1.75),
            "color": VIVID_PALETTE[i % len(VIVID_PALETTE)],
            "trim": glm.vec3(1.00, 0.86, 0.22),
        })
    return raiders


def _spawn_mines_and_beacons(lvl: int, difficulty: str = "HARD", hp_mult: float = 1.0):
    mine_count = min(16, 7 + lvl + (4 if difficulty == "HARD" else 2))
    mines = []
    for i in range(mine_count):
        ang = i * (math.tau / mine_count) + random.uniform(-0.2, 0.2)
        rad = random.uniform(12.0, 32.0)
        mines.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-3.0, 3.0), math.sin(ang) * rad),
            "vel": glm.vec3(random.uniform(-3.2, 3.2), random.uniform(-1.2, 1.2), random.uniform(-3.2, 3.2)),
            "spin": random.uniform(0.0, math.tau),
            "hp": max(2, int(round((2 + lvl // 2) * hp_mult))),
            "color": glm.vec3(1.00, 0.24, 0.56),
        })

    beacons = []
    for i in range(4):
        ang = i * (math.tau / 4.0) + 0.55
        rad = 15.0 + i * 4.2
        beacons.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-2.2, 2.2), math.sin(ang) * rad),
            "angle": ang,
            "orbit_radius": rad,
            "orbit_speed": 0.45 + lvl * 0.03,
            "spin": 0.0,
            "hp": max(3, int(round((2 + lvl // 2) * hp_mult))),
            "color": glm.vec3(0.22, 1.00, 0.78),
        })

    cells = []
    for i in range(3):
        ang = i * (math.tau / 3.0) + 1.1
        rad = 15.0 + i * 3.8
        cells.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-1.8, 2.2), math.sin(ang) * rad),
            "angle": ang,
            "orbit_radius": rad,
            "orbit_speed": 0.50 + lvl * 0.025,
            "spin": random.uniform(0.0, math.tau),
            "color": glm.vec3(0.32, 0.96, 1.00),
        })

    return mines, beacons, cells


def _init_planet_targets(planets, lvl: int, hp_mult: float = 1.0):
    for i, pl in enumerate(planets):
        pl.hp = max(10, int(round((11 + lvl * 4) * hp_mult)))
        pl.alive = True
        pl.color = VIVID_PALETTE[(i + lvl) % len(VIVID_PALETTE)]


def _spawn_golden_star_for_level(lvl: int):
    angle = random.uniform(-0.7, 0.7)
    radius = random.uniform(13.0, 20.5)
    base_y = random.uniform(-1.5, 2.2)
    return {
        "pos": glm.vec3(math.cos(angle) * radius, base_y, math.sin(angle) * radius),
        "base_y": base_y,
        "angle": angle,
        "orbit_radius": radius,
        "orbit_speed": 0.30 + lvl * 0.025,
        "spin": 0.0,
        "active": True,
    }


def _spawn_relays_and_monoliths(lvl: int, hp_mult: float = 1.0):
    relays = []
    for i in range(4):
        ang = i * (math.tau / 4.0) + 0.4
        rad = 16.0 + i * 4.5
        relays.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-2.5, 2.5), math.sin(ang) * rad),
            "angle": ang,
            "orbit_radius": rad,
            "orbit_speed": 0.36 + lvl * 0.025,
            "spin": 0.0,
            "hp": max(4, int(round((3 + lvl) * hp_mult))),
            "color": glm.vec3(0.24, 0.98, 0.82),
        })

    monoliths = []
    for i in range(5):
        ang = i * (math.tau / 5.0) + 0.85
        rad = 21.0 + (i % 2) * 6.5
        monoliths.append({
            "pos": glm.vec3(math.cos(ang) * rad, random.uniform(-3.0, 3.0), math.sin(ang) * rad),
            "spin": random.uniform(0.0, math.tau),
            "hp": max(5, int(round((4 + lvl) * hp_mult))),
            "color": glm.vec3(0.80, 0.34, 1.00),
        })

    return relays, monoliths


def _compute_proximity_warnings(
    ship_pos: glm.vec3,
    right: glm.vec3,
    up_dir: glm.vec3,
    bolts,
    raiders,
    drones,
    asteroids,
    boss,
    planets=None,
    gates=None,
    relays=None,
    monoliths=None,
    mines=None,
    beacons=None,
    star_radius: float = STAR_RADIUS,
):
    warnings = []
    sx_pos, sy_pos, sz_pos = ship_pos.x, ship_pos.y, ship_pos.z
    rx, ry, rz = right.x, right.y, right.z
    ux, uy, uz = up_dir.x, up_dir.y, up_dir.z

    def add_threat(t_pos: glm.vec3, alert_radius: float, label: str, weight: float = 1.0):
        dx = t_pos.x - sx_pos
        dy = t_pos.y - sy_pos
        dz = t_pos.z - sz_pos
        d2 = dx * dx + dy * dy + dz * dz
        if d2 <= 1e-6 or d2 > alert_radius * alert_radius:
            return
        dist = math.sqrt(d2)
        urgency = max(0.15, min(1.0, (1.0 - dist / alert_radius) * weight))
        warnings.append({
            "sx": dx * rx + dy * ry + dz * rz,
            "sy": -(dx * ux + dy * uy + dz * uz),
            "urgency": urgency,
            "label": label,
        })

    star_alert = star_radius + 11.5
    star_d2 = sx_pos * sx_pos + sy_pos * sy_pos + sz_pos * sz_pos
    if 1e-6 < star_d2 < star_alert * star_alert:
        star_dist = math.sqrt(star_d2)
        urgency = max(0.20, min(1.0, 1.0 - max(0.0, star_dist - star_radius) / 11.5))
        warnings.append({
            "sx": -sx_pos * rx - sy_pos * ry - sz_pos * rz,
            "sy": sx_pos * ux + sy_pos * uy + sz_pos * uz,
            "urgency": urgency,
            "label": "STAR",
        })

    for b in bolts:
        if b.source == "enemy":
            add_threat(b.pos, 18.0, "BOLT", 1.15)
    for rdr in raiders:
        add_threat(rdr["pos"], 15.5, "RAIDER", 1.05)
    for d in drones:
        add_threat(d.pos, 14.5, "DRONE", 1.0)
    for m in mines or ():
        add_threat(m["pos"], 13.5, "MINE", 1.1)
    for ast in asteroids:
        add_threat(ast.pos, 12.0 + ast.radius, "ASTEROID", 0.92)
    if boss is not None:
        add_threat(boss["pos"], 21.0, "BOSS", 1.15)
    if planets:
        for pl in planets:
            if getattr(pl, "alive", True):
                add_threat(pl.pos, 11.0 + pl.radius, "PLANET", 0.85)
    if gates:
        for g in gates:
            add_threat(g.pos, 11.0, "GATE", 0.80)
    if relays:
        for rl in relays:
            add_threat(rl["pos"], 11.0, "RELAY", 0.80)
    if monoliths:
        for mn in monoliths:
            add_threat(mn["pos"], 11.5, "MONOLITH", 0.85)
    for bc in beacons or ():
        add_threat(bc["pos"], 11.0, "BEACON", 0.82)

    return warnings


def _draw_fighter_hull(
    lit: ShaderCache,
    cube_mesh,
    base_mat: glm.mat4,
    scale_factor: float,
    primary_col: glm.vec3,
    trim_col: glm.vec3,
    accent_col: glm.vec3,
    emissive_base: float = 0.28,
    spec_profile: dict | None = None,
):
    m_root = glm.scale(base_mat, glm.vec3(scale_factor))
    fus_scale = spec_profile["fuselage_scale"] if spec_profile else glm.vec3(0.56, 0.30, 1.95)
    wing_span = spec_profile["wing_span"] if spec_profile else 3.15
    prong_len = spec_profile["prong_len"] if spec_profile else 1.18
    tip_x = wing_span * 0.49
    fang_x = max(0.65, wing_span * 0.25)

    lit.vec3("uTint", primary_col)
    lit.float("uEmissive", emissive_base)
    lit.mat4("model", glm.scale(m_root, fus_scale))
    cube_mesh.draw()

    lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(0.0, 0.24, -0.22)), glm.vec3(0.10, 0.32, 0.85)))
    cube_mesh.draw()

    lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(0.0, -0.02, -0.20)), glm.vec3(wing_span, 0.07, 0.78)))
    cube_mesh.draw()

    for sx in (-tip_x, tip_x):
        lit.vec3("uTint", trim_col)
        lit.float("uEmissive", emissive_base + 0.20)
        lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(sx, 0.14, -0.35)), glm.vec3(0.09, 0.34, 0.56)))
        cube_mesh.draw()

    for fx in (-fang_x, fang_x):
        lit.vec3("uTint", accent_col)
        lit.float("uEmissive", emissive_base + 0.25)
        lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(fx, 0.02, 0.95 + prong_len * 0.15)), glm.vec3(0.15, 0.13, prong_len)))
        cube_mesh.draw()

    lit.vec3("uTint", accent_col)
    lit.float("uEmissive", emissive_base + 0.30)
    lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(0.0, -0.02, 1.25)), glm.vec3(0.16, 0.12, 0.85)))
    cube_mesh.draw()
    lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(0.0, 0.08, 0.78)), glm.vec3(0.30, 0.18, 0.76)))
    cube_mesh.draw()

    for eng_x in (-0.36, 0.36):
        lit.vec3("uTint", trim_col)
        lit.float("uEmissive", emissive_base + 0.45)
        lit.mat4("model", glm.scale(glm.translate(m_root, glm.vec3(eng_x, 0.0, -1.06)), glm.vec3(0.22, 0.22, 0.34)))
        cube_mesh.draw()


def main():
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    window = glfw.create_window(1280, 800, "SOLARIS // Space Combat", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(0)

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    try:
        lit_prog = _compile_shader_pair(UPGRADED_LIT_VS, UPGRADED_LIT_FS)
    except Exception:
        lit_prog = compile_program(SHADER_DIR / "lit.vs", SHADER_DIR / "lit.fs")

    try:
        unlit_prog = _compile_shader_pair(UPGRADED_UNLIT_VS, UPGRADED_UNLIT_FS)
    except Exception:
        unlit_prog = compile_program(SHADER_DIR / "unlit.vs", SHADER_DIR / "unlit.fs")

    lit = ShaderCache(lit_prog)
    unlit = ShaderCache(unlit_prog)

    hud = HudRenderer()
    sound = SoundManager(enabled=True)

    res_dir = find_resources_dir()
    tex_dir = res_dir / "textures"
    model_dir = res_dir / "models" / "scene"

    hull_diff = load_texture_2d(tex_dir / "container2.png", is_specular=False)
    hull_spec = load_texture_2d(tex_dir / "container2_specular.png", is_specular=True)
    rock_diff = load_texture_2d(tex_dir / "container.jpg", is_specular=False)
    gate_diff = load_texture_2d(model_dir / "torus_diffuse.png", is_specular=False)
    gate_spec = load_texture_2d(model_dir / "torus_specular.png", is_specular=True)

    cube_mesh = create_cube_mesh()
    sphere_mesh = create_sphere_mesh(radius=1.0, sectors=16, stacks=10)
    sky_mesh = create_sphere_mesh(radius=145.0, sectors=18, stacks=12)
    creature_mesh = create_crystal_mesh(radius=0.74)
    money_mesh = create_torus_mesh(major_r=0.48, minor_r=0.15, seg_u=14, seg_v=8)
    ring_mesh = create_torus_mesh(major_r=1.0, minor_r=0.14, seg_u=20, seg_v=8)
    gate_mesh = load_obj_or_torus(model_dir / "scene.obj")
    starfield = build_starfield(320)
    star_river = build_star_river(200)

    coins, selected_ship_id, unlocked_ship_ids, difficulty = load_hangar_state()
    difficulty_idx = DIFFICULTY_ORDER.index(difficulty) if difficulty in DIFFICULTY_ORDER else 2
    ship_idx = next((i for i, s in enumerate(SHIP_CATALOG) if s["id"] == selected_ship_id), 0)
    ship_status_msg = ""
    last_round_coins = 0
    round_coins_earned = 0

    # Regular playing mode is default; multiplayer must be activated in the menu.
    multiplayer_mode = False
    split_screen = False

    def get_active_ship_spec() -> dict:
        return SHIP_BY_ID.get(selected_ship_id, SHIP_CATALOG[0])

    def get_p2_ship_spec() -> dict:
        alt_id = "aegis" if selected_ship_id != "aegis" else "vanguard"
        return SHIP_BY_ID.get(alt_id, SHIP_CATALOG[1])

    def get_diff_cfg() -> dict:
        return DIFFICULTY_CONFIGS.get(difficulty, DIFFICULTY_CONFIGS["HARD"])

    ship1 = PlayerShip(pos=glm.vec3(0.0, 1.5, 21.0), vel=glm.vec3(0.0, 0.0, 0.0), invuln=2.5)
    ship2 = PlayerShip(pos=glm.vec3(3.2, 1.5, 21.0), vel=glm.vec3(4.5, 0.0, 0.0), invuln=2.5)
    ship2.lives = 0

    p1_kill_progress = 0
    p1_beam_ready = False
    p1_mega_beam_timer = 0.0
    p1_overdrive_timer = 0.0
    p1_overdrive_cooldown = 0.0

    p2_kill_progress = 0
    p2_beam_ready = False
    p2_mega_beam_timer = 0.0
    p2_overdrive_timer = 0.0
    p2_overdrive_cooldown = 0.0

    mega_beam_duration = 0.75

    planets = create_orbital_planets()
    _init_planet_targets(planets, 1, get_diff_cfg()["hp_mult"])

    asteroids = []
    creatures = []
    money_items = []
    drones = []
    raiders = []
    gates = []
    relays = []
    monoliths = []
    mines = []
    beacons = []
    cells = []
    golden_star = None
    bolts = []
    particles = []
    shockwaves = []
    boss = None

    boss_explosion_timer = 0.0
    boss_blast_tick = 0.0
    boss_blast_pos = glm.vec3(0.0, 2.5, -28.0)
    boss_blast_col = glm.vec3(1.0, 0.22, 0.48)
    boss_blast_ring = glm.vec3(1.0, 0.88, 0.24)

    current_fov = 64.0
    combo_mult = 1
    combo_timer = 0.0

    sector_destroyed = 0
    sector_quota = compute_level_quota(1, get_diff_cfg()["quota_mult"], two_players=False)

    top_results = load_top_results(limit=5)
    best_score = top_results[0]["score"] if top_results else 0

    state = "MENU"
    menu_idx = 0
    menu_item_count = 7
    settings_idx = 0
    score = 0
    level = 1
    level_banner_timer = 0.0
    warp_stream_timer = 0.0
    warp_stream_duration = 2.8
    river_origin = glm.vec3(0.0, 1.5, 20.0)
    river_fwd = glm.vec3(0.0, 0.0, -1.0)
    river_right = glm.vec3(1.0, 0.0, 0.0)
    hazard_pulse_timer = 4.2
    shake_timer = 0.0
    hit_flash = 0.0
    stream_timer = 0.0
    cam_pos = glm.vec3(0.0, 5.8, 30.0)

    prev_up = False
    prev_down = False
    prev_enter = False
    prev_esc = False
    prev_m = False
    prev_space = False
    prev_p = False
    prev_r = False
    prev_f = False
    prev_b = False
    prev_x = False
    prev_j = False
    prev_k = False
    prev_l = False
    prev_g = False
    last_time = glfw.get_time()

    def is_two_player_active() -> bool:
        return multiplayer_mode and ship2.lives > 0

    def any_player_alive() -> bool:
        return ship1.lives > 0 or (multiplayer_mode and ship2.lives > 0)

    def active_reference_ship() -> PlayerShip:
        if ship1.lives > 0:
            return ship1
        return ship2 if multiplayer_mode else ship1

    def award_coins(amount: int, count_toward_round: bool = True):
        nonlocal coins, round_coins_earned
        if amount <= 0:
            return
        scaled = max(1, int(round(amount * get_diff_cfg()["coin_mult"])))
        coins += scaled
        if count_toward_round:
            round_coins_earned += scaled
        save_hangar_state(coins, selected_ship_id, unlocked_ship_ids, difficulty)

    def add_score(base_pts: int, any_overdrive: bool = False):
        nonlocal score, combo_mult, combo_timer
        mult = combo_mult * (2 if any_overdrive else 1)
        scaled = max(1, int(round(base_pts * mult * get_diff_cfg()["score_mult"])))
        score += scaled
        combo_timer = 3.8
        combo_mult = min(6, combo_mult + (1 if base_pts >= 220 else 0))

    def register_kill(player_idx: int = 1, count_toward_quota: bool = True):
        nonlocal sector_destroyed
        nonlocal p1_kill_progress, p1_beam_ready, p2_kill_progress, p2_beam_ready
        if count_toward_quota:
            sector_destroyed += 1
        if player_idx == 2 and multiplayer_mode:
            if not p2_beam_ready:
                step = 2 if p2_overdrive_timer > 0.0 else 1
                p2_kill_progress = min(8, p2_kill_progress + step)
                if p2_kill_progress >= 8:
                    p2_beam_ready = True
        else:
            if not p1_beam_ready:
                step = 2 if p1_overdrive_timer > 0.0 else 1
                p1_kill_progress = min(8, p1_kill_progress + step)
                if p1_kill_progress >= 8:
                    p1_beam_ready = True

    def spawn_explosion(center: glm.vec3, base_color: glm.vec3, count: int = 12, speed: float = 7.5, cap: int = 180):
        max_new = max(0, cap - len(particles))
        for _ in range(min(count, max_new)):
            d = glm.vec3(
                random.uniform(-1.0, 1.0),
                random.uniform(-1.0, 1.0),
                random.uniform(-1.0, 1.0),
            )
            if glm.length(d) > 0.001:
                d = glm.normalize(d)
            v = d * random.uniform(speed * 0.35, speed)
            c = base_color if random.random() < 0.45 else random.choice(VIVID_PALETTE)
            particles.append(Particle(center, v, c, random.uniform(0.26, 0.62), random.uniform(0.50, 1.10)))

    def _emit_boss_blast_wave(center: glm.vec3, base_col: glm.vec3, ring_col: glm.vec3, scale_mult: float = 1.0):
        offset = glm.vec3(
            random.uniform(-6.5, 6.5),
            random.uniform(-3.2, 3.2),
            random.uniform(-6.5, 6.5),
        )
        blast_pt = center + offset
        c1 = random.choice(VIVID_PALETTE)
        c2 = random.choice(VIVID_PALETTE)
        c3 = random.choice(VIVID_PALETTE)
        shockwaves.append(Shockwave(blast_pt, c1, max_radius=30.0 * scale_mult, duration=1.45))
        shockwaves.append(Shockwave(blast_pt, c2, max_radius=42.0 * scale_mult, duration=1.80))
        shockwaves.append(Shockwave(center, c3, max_radius=54.0 * scale_mult, duration=2.05))
        spawn_explosion(blast_pt, base_col, count=52, speed=22.0 * scale_mult, cap=460)
        spawn_explosion(blast_pt, ring_col, count=36, speed=27.0 * scale_mult, cap=460)

    def explode_box(pos: glm.vec3, color: glm.vec3):
        spawn_explosion(pos, color, count=14, speed=9.0)
        shockwaves.append(Shockwave(pos, color, max_radius=6.8, duration=0.45))
        shockwaves.append(Shockwave(pos, glm.vec3(0.25, 0.96, 1.0), max_radius=4.2, duration=0.35))

    def destroy_planet(pl, p_idx: int = 1):
        nonlocal shake_timer
        pl.alive = False
        shake_timer = 0.48
        add_score(950, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(25)
        register_kill(p_idx, True)
        shockwaves.append(Shockwave(pl.pos, pl.color, max_radius=pl.radius * 7.5, duration=0.85))
        shockwaves.append(Shockwave(pl.pos, glm.vec3(1.0, 0.35, 0.85), max_radius=pl.radius * 5.0, duration=0.60))
        spawn_explosion(pl.pos, pl.color, count=20, speed=11.0)
        for _ in range(3):
            money_items.append(spawn_flying_money(pl.pos, value=250 + level * 40))

    def destroy_gate(g, p_idx: int = 1):
        add_score(450, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(12)
        register_kill(p_idx, True)
        shockwaves.append(Shockwave(g.pos, g.color, max_radius=9.5, duration=0.55))
        spawn_explosion(g.pos, g.color, count=14, speed=8.5)
        money_items.append(spawn_flying_money(g.pos, value=220))

    def destroy_relay(rl, p_idx: int = 1):
        add_score(350, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(10)
        register_kill(p_idx, True)
        for ps in (ship1, ship2):
            if ps.lives > 0:
                ps.energy = min(100.0, ps.energy + 20.0)
        shockwaves.append(Shockwave(rl["pos"], rl["color"], max_radius=8.0, duration=0.5))
        spawn_explosion(rl["pos"], rl["color"], count=14, speed=8.0)
        money_items.append(spawn_flying_money(rl["pos"], value=180))

    def destroy_monolith(mn, p_idx: int = 1):
        add_score(400, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(12)
        register_kill(p_idx, True)
        shockwaves.append(Shockwave(mn["pos"], mn["color"], max_radius=8.5, duration=0.55))
        spawn_explosion(mn["pos"], mn["color"], count=14, speed=9.0)
        creatures.append(spawn_pop_creature(mn["pos"]))

    def destroy_mine(m_obj, p_idx: int = 1):
        add_score(320, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(9)
        register_kill(p_idx, True)
        explode_box(m_obj["pos"], m_obj["color"])

    def destroy_beacon(bc, p_idx: int = 1):
        add_score(380, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(11)
        register_kill(p_idx, True)
        for ps in (ship1, ship2):
            if ps.lives > 0:
                ps.energy = min(100.0, ps.energy + 15.0)
        shockwaves.append(Shockwave(bc["pos"], bc["color"], max_radius=8.5, duration=0.5))
        spawn_explosion(bc["pos"], bc["color"], count=14, speed=8.5)

    def destroy_raider(rdr, p_idx: int = 1):
        add_score(600, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(18)
        register_kill(p_idx, True)
        shockwaves.append(Shockwave(rdr["pos"], rdr["color"], max_radius=8.5, duration=0.5))
        spawn_explosion(rdr["pos"], rdr["color"], count=16, speed=8.8)
        money_items.append(spawn_flying_money(rdr["pos"], value=260 + level * 30))

    def collect_golden_star(ps: PlayerShip):
        nonlocal golden_star
        if golden_star is None or not golden_star["active"]:
            return
        g_pos = glm.vec3(golden_star["pos"])
        golden_star["active"] = False
        ps.energy = min(100.0, ps.energy + 65.0)
        add_score(1000, p1_overdrive_timer > 0.0 or p2_overdrive_timer > 0.0)
        award_coins(35)
        shockwaves.append(Shockwave(g_pos, glm.vec3(1.0, 0.88, 0.20), max_radius=18.0, duration=0.80))
        shockwaves.append(Shockwave(g_pos, glm.vec3(0.25, 1.0, 0.72), max_radius=12.0, duration=0.55))
        spawn_explosion(g_pos, glm.vec3(1.0, 0.88, 0.22), count=20, speed=10.0)

    def trigger_overdrive_surge(p_idx: int):
        nonlocal p1_overdrive_timer, p1_overdrive_cooldown, p2_overdrive_timer, p2_overdrive_cooldown, shake_timer
        if state != "PLAYING":
            return
        if p_idx == 2 and not multiplayer_mode:
            return
        ps = ship1 if p_idx == 1 else ship2
        if ps.lives <= 0:
            return
        if p_idx == 1:
            if p1_overdrive_timer > 0.0 or p1_overdrive_cooldown > 0.0 or ps.energy < 70.0:
                return
            ps.energy -= 70.0
            p1_overdrive_timer = 4.5
            p1_overdrive_cooldown = 9.0
        else:
            if p2_overdrive_timer > 0.0 or p2_overdrive_cooldown > 0.0 or ps.energy < 70.0:
                return
            ps.energy -= 70.0
            p2_overdrive_timer = 4.5
            p2_overdrive_cooldown = 9.0
        ps.invuln = max(ps.invuln, 1.2)
        shake_timer = max(shake_timer, 0.28)
        shockwaves.append(Shockwave(ps.pos, glm.vec3(0.25, 1.0, 0.68), max_radius=13.5, duration=0.55))
        shockwaves.append(Shockwave(ps.pos, glm.vec3(1.0, 0.86, 0.25), max_radius=8.5, duration=0.42))
        spawn_explosion(ps.pos, glm.vec3(0.25, 1.0, 0.68), count=16, speed=9.0)

    def pop_loot_from_box(pos: glm.vec3):
        creatures.append(spawn_pop_creature(pos))
        money_items.append(spawn_flying_money(pos, value=150 + level * 30))

    def shooter_muzzle_point(ps: PlayerShip) -> tuple[glm.vec3, glm.vec3]:
        b_fwd = glm.normalize(ps.forward_dir())
        muzzle = ps.pos + b_fwd * 1.75 + glm.vec3(0.0, 0.04, 0.0)
        return muzzle, b_fwd

    def start_universe_stream():
        nonlocal state, warp_stream_timer, river_origin, river_fwd, river_right
        round_bonus = 85 + level * 45
        award_coins(round_bonus)
        state = "WARP_STREAM"
        warp_stream_timer = warp_stream_duration
        add_score(550 * level)
        ref_ship = active_reference_ship()
        for ps in (ship1, ship2):
            if ps.lives > 0:
                ps.invuln = warp_stream_duration + 0.8
                ps.energy = min(100.0, ps.energy + 25.0)
        bolts.clear()
        river_origin = glm.vec3(ref_ship.pos)
        river_fwd = ref_ship.forward_dir()
        river_right = ref_ship.right_dir()
        shockwaves.append(Shockwave(ref_ship.pos, glm.vec3(0.25, 0.96, 1.0), max_radius=20.0, duration=0.85))
        shockwaves.append(Shockwave(ref_ship.pos, glm.vec3(1.00, 0.32, 0.78), max_radius=14.0, duration=0.65))
        spawn_explosion(ref_ship.pos, glm.vec3(0.45, 0.92, 1.0), count=18, speed=9.5)

    def handle_boss_defeated():
        nonlocal boss, shake_timer, hit_flash, sector_destroyed, boss_explosion_timer, boss_blast_tick, boss_blast_pos, boss_blast_col, boss_blast_ring
        if boss is None:
            return
        boss_blast_pos = glm.vec3(boss["pos"])
        boss_blast_col = boss["color"]
        boss_blast_ring = boss["ring_col"]
        boss = None
        drones.clear()
        raiders.clear()
        mines.clear()
        bolts.clear()
        sector_destroyed = sector_quota
        for ps in (ship1, ship2):
            if ps.lives > 0:
                ps.invuln = max(ps.invuln, BOSS_EXPLOSION_DURATION + 0.8)
        shake_timer = BOSS_EXPLOSION_DURATION
        hit_flash = 1.0
        boss_explosion_timer = BOSS_EXPLOSION_DURATION
        boss_blast_tick = 0.0
        add_score(4500 * max(1, level // 3))
        award_coins(160 + level * 45)
        for _ in range(10):
            money_items.append(spawn_flying_money(boss_blast_pos, value=350))
        _emit_boss_blast_wave(boss_blast_pos, boss_blast_col, boss_blast_ring, scale_mult=1.65)

    def apply_area_hit(
        hit_pred,
        p_idx: int,
        boss_sector_flag: bool,
        enemy_dmg: int,
        drone_score: int,
        drone_coins: int,
        drone_loot_val: int,
        ast_score: int,
        boss_dmg: int,
        planet_dmg: int = 0,
        clear_enemy_bolts: bool = False,
    ):
        nonlocal boss
        any_od = p1_overdrive_timer > 0.0 or (multiplayer_mode and p2_overdrive_timer > 0.0)

        if clear_enemy_bolts:
            for b in bolts[:]:
                if b.source == "enemy" and hit_pred(b.pos, 0.55):
                    bolts.remove(b)

        for rdr in raiders[:]:
            if hit_pred(rdr["pos"], 1.15):
                rdr["hp"] -= enemy_dmg
                spawn_explosion(rdr["pos"], rdr["color"], count=8, speed=7.0)
                if rdr["hp"] <= 0:
                    destroy_raider(rdr, p_idx)
                    raiders.remove(rdr)

        for drone in drones[:]:
            if hit_pred(drone.pos, 1.25):
                drone.hp -= enemy_dmg
                spawn_explosion(drone.pos, drone.color, count=8, speed=7.0)
                if drone.hp <= 0:
                    add_score(drone_score, any_od)
                    award_coins(drone_coins)
                    register_kill(p_idx, True)
                    money_items.append(spawn_flying_money(drone.pos, value=drone_loot_val))
                    drones.remove(drone)

        for m_obj in mines[:]:
            if hit_pred(m_obj["pos"], 1.35):
                destroy_mine(m_obj, p_idx)
                mines.remove(m_obj)

        for bc in beacons[:]:
            if hit_pred(bc["pos"], 1.4):
                destroy_beacon(bc, p_idx)
                beacons.remove(bc)

        for ast in asteroids[:]:
            if hit_pred(ast.pos, ast.radius):
                add_score(ast_score, any_od)
                register_kill(p_idx, True)
                pop_loot_from_box(ast.pos)
                explode_box(ast.pos, ast.color)
                asteroids.remove(ast)
                new_ast = spawn_orbiting_asteroid(level)
                new_ast.hp = max(2, int(round(new_ast.hp * get_diff_cfg()["hp_mult"])))
                asteroids.append(new_ast)

        for g in gates[:]:
            if hit_pred(g.pos, 2.2):
                destroy_gate(g, p_idx)
                gates.remove(g)

        for rl in relays[:]:
            if hit_pred(rl["pos"], 1.4):
                destroy_relay(rl, p_idx)
                relays.remove(rl)

        for mn in monoliths[:]:
            if hit_pred(mn["pos"], 1.6):
                destroy_monolith(mn, p_idx)
                monoliths.remove(mn)

        if not boss_sector_flag and planet_dmg > 0:
            for pl in planets:
                if getattr(pl, "alive", True) and hit_pred(pl.pos, pl.radius):
                    pl.hp -= planet_dmg
                    spawn_explosion(pl.pos, pl.color, count=8, speed=7.5)
                    if pl.hp <= 0:
                        destroy_planet(pl, p_idx)

        if boss is not None and hit_pred(boss["pos"], 4.8):
            boss["hp"] -= boss_dmg
            spawn_explosion(boss["pos"], boss["ring_col"], count=10, speed=8.0)
            if boss["hp"] <= 0:
                handle_boss_defeated()

    def apply_mega_beam_damage(
        muzzle: glm.vec3,
        b_fwd: glm.vec3,
        boss_sector_flag: bool,
        p_idx: int = 1,
        beam_len: float = 64.0,
        beam_radius: float = 4.2,
    ):
        spec = get_active_ship_spec() if p_idx == 1 else get_p2_ship_spec()
        beam_dmg = max(3, int(round(spec["fire_power"] * 0.75)))

        def hits_beam(pt: glm.vec3, extra_r: float = 0.95) -> bool:
            rel = pt - muzzle
            proj_dist = glm.dot(rel, b_fwd)
            if proj_dist < -0.5 or proj_dist > beam_len:
                return False
            closest = muzzle + b_fwd * max(0.0, proj_dist)
            diff = pt - closest
            r_tot = beam_radius + extra_r
            return (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z) <= (r_tot * r_tot)

        apply_area_hit(
            hits_beam,
            p_idx=p_idx,
            boss_sector_flag=boss_sector_flag,
            enemy_dmg=beam_dmg,
            drone_score=350,
            drone_coins=10,
            drone_loot_val=220,
            ast_score=120,
            boss_dmg=beam_dmg,
            planet_dmg=beam_dmg,
            clear_enemy_bolts=True,
        )

    def fire_mega_beam(p_idx: int, boss_sector_flag: bool):
        nonlocal p1_beam_ready, p1_kill_progress, p1_mega_beam_timer, p2_beam_ready, p2_kill_progress, p2_mega_beam_timer, shake_timer
        if state != "PLAYING":
            return
        if p_idx == 2 and not multiplayer_mode:
            return
        ps = ship1 if p_idx == 1 else ship2
        if ps.lives <= 0:
            return
        if p_idx == 1:
            if not p1_beam_ready:
                return
            p1_beam_ready = False
            p1_kill_progress = 0
            p1_mega_beam_timer = mega_beam_duration
        else:
            if not p2_beam_ready:
                return
            p2_beam_ready = False
            p2_kill_progress = 0
            p2_mega_beam_timer = mega_beam_duration
        shake_timer = max(shake_timer, 0.40)
        muzzle, b_fwd = shooter_muzzle_point(ps)
        shockwaves.append(Shockwave(muzzle, glm.vec3(0.35, 0.98, 1.0), max_radius=9.5, duration=0.45))
        spawn_explosion(muzzle, glm.vec3(1.0, 0.42, 0.92), count=16, speed=9.5)
        apply_mega_beam_damage(muzzle, b_fwd, boss_sector_flag=boss_sector_flag, p_idx=p_idx)

    def trigger_shockwave_pulse(p_idx: int, boss_sector_flag: bool):
        if p_idx == 2 and not multiplayer_mode:
            return
        ps = ship1 if p_idx == 1 else ship2
        if ps.lives <= 0 or ps.energy < 55.0 or ps.pulse_cooldown > 0.0:
            return
        ps.energy -= 55.0
        ps.pulse_cooldown = 1.4
        shockwaves.append(Shockwave(ps.pos, glm.vec3(0.25, 0.95, 1.0), max_radius=13.5, duration=0.65))
        shockwaves.append(Shockwave(ps.pos, glm.vec3(1.0, 0.35, 0.85), max_radius=9.5, duration=0.50))
        spawn_explosion(ps.pos, glm.vec3(0.3, 0.95, 1.0), count=14, speed=8.5)

        def hits_pulse(pt: glm.vec3, extra_r: float = 0.0) -> bool:
            return glm.length(pt - ps.pos) < (13.5 + extra_r)

        apply_area_hit(
            hits_pulse,
            p_idx=p_idx,
            boss_sector_flag=boss_sector_flag,
            enemy_dmg=2,
            drone_score=300,
            drone_coins=10,
            drone_loot_val=200,
            ast_score=100,
            boss_dmg=5,
            planet_dmg=4,
            clear_enemy_bolts=True,
        )

    def damage_player(ps: PlayerShip, p_idx: int = 1, invuln_duration: float = 1.0, shake: float = 0.34):
        nonlocal shake_timer, hit_flash, state, top_results, best_score, combo_mult, combo_timer, last_round_coins
        if ps.lives <= 0 or ps.invuln > 0.0 or state != "PLAYING":
            return
        if p_idx == 1 and p1_overdrive_timer > 0.0:
            return
        if p_idx == 2 and p2_overdrive_timer > 0.0:
            return

        cfg = get_diff_cfg()
        lives_lost = 2 if (cfg["damage_mult"] >= 1.80 and random.random() < 0.45) else 1
        ps.lives = max(0, ps.lives - lives_lost)
        ps.energy = max(0.0, ps.energy - 30.0 * cfg["damage_mult"])
        ps.invuln = invuln_duration * (0.95 if difficulty == "EASY" else (0.80 if difficulty == "MEDIUM" else 0.65))
        combo_mult = 1
        combo_timer = 0.0
        shake_timer = max(shake_timer, shake * cfg["damage_mult"])
        hit_flash = 1.0
        spawn_explosion(ps.pos, glm.vec3(1.0, 0.25, 0.35), count=12, speed=7.5)

        if not any_player_alive():
            completion_coins = 40 + level * 25
            award_coins(completion_coins)
            last_round_coins = round_coins_earned
            state = "GAMEOVER"
            top_results = save_run_result(score, level, limit=5)
            best_score = top_results[0]["score"] if top_results else max(best_score, score)
            spawn_explosion(ps.pos, glm.vec3(1.0, 0.6, 0.15), count=20, speed=10.0)

    def _scale_drone_for_difficulty(drone, lvl: int, cfg: dict):
        drone.hp = max(2, int(round((2 + lvl // 2) * cfg["hp_mult"])))
        drone.vel *= cfg["enemy_speed_mult"]
        drone.fire_timer = max(0.45, drone.fire_timer / cfg["fire_rate_mult"])
        return drone

    def _target_drone_cap(lvl: int, diff_name: str, boss_mode: bool) -> int:
        if boss_mode:
            return 16 + lvl * 3 + (5 if diff_name == "HARD" else (2 if diff_name == "MEDIUM" else 0))
        diff_mult = 1.95 if diff_name == "HARD" else (1.65 if diff_name == "MEDIUM" else 1.40)
        return max(18, int(round((16 + lvl * 6) * diff_mult)))

    def setup_level(lvl: int):
        nonlocal boss, golden_star, relays, monoliths, raiders, mines, beacons, cells, sector_destroyed, sector_quota, boss_explosion_timer, boss_blast_tick
        cfg = get_diff_cfg()
        asteroids.clear()
        drones.clear()
        gates.clear()
        boss_explosion_timer = 0.0
        boss_blast_tick = 0.0
        sector_destroyed = 0
        sector_quota = compute_level_quota(lvl, cfg["quota_mult"], two_players=multiplayer_mode)

        _init_planet_targets(planets, lvl, cfg["hp_mult"])
        golden_star = _spawn_golden_star_for_level(lvl)
        relays, monoliths = _spawn_relays_and_monoliths(lvl, cfg["hp_mult"])
        raiders = spawn_raider_ships(lvl, difficulty, cfg["hp_mult"], two_players=multiplayer_mode)
        mines, beacons, cells = _spawn_mines_and_beacons(lvl, difficulty, cfg["hp_mult"])

        boss_mode = is_boss_sector(lvl)
        if boss_mode:
            boss = spawn_dreadnought_boss(lvl, speed_mult=cfg["enemy_speed_mult"], hp_mult=cfg["hp_mult"], two_players=multiplayer_mode)
            escort_cnt = _target_drone_cap(lvl, difficulty, True)
            for _ in range(escort_cnt):
                drones.append(_scale_drone_for_difficulty(spawn_enemy_drone(lvl), lvl, cfg))
            return

        boss = None
        for _ in range(38 + lvl * 6):
            ast = spawn_orbiting_asteroid(lvl)
            ast.hp = max(2, int(round(ast.hp * cfg["hp_mult"])))
            asteroids.append(ast)
        drone_cnt = _target_drone_cap(lvl, difficulty, False)
        for _ in range(drone_cnt):
            drones.append(_scale_drone_for_difficulty(spawn_enemy_drone(lvl), lvl, cfg))
        for i in range(6):
            gates.append(
                WarpGate(
                    orbit_radius=12.0 + i * 4.2,
                    angle=i * (math.tau / 6.0),
                    y_offset=random.uniform(-4.0, 4.0),
                    color=VIVID_PALETTE[i % len(VIVID_PALETTE)],
                )
            )
            gates[-1].hp = max(4, int(round((3 + lvl) * cfg["hp_mult"])))

    def finish_universe_stream():
        nonlocal level, state, level_banner_timer, hazard_pulse_timer
        level += 1
        setup_level(level)
        new_theme = get_level_theme(level)
        ref_ship = active_reference_ship()
        shockwaves.append(Shockwave(ref_ship.pos, new_theme["accent"], max_radius=18.0, duration=0.8))
        spawn_explosion(ref_ship.pos, new_theme["star"], count=16, speed=9.5)
        level_banner_timer = 2.6
        hazard_pulse_timer = max(1.8, 4.2 - level * 0.32)
        state = "PLAYING"

    def start_new_game():
        nonlocal score, level, level_banner_timer, warp_stream_timer, hazard_pulse_timer, state, shake_timer, hit_flash, stream_timer, cam_pos, current_fov, combo_mult, combo_timer, round_coins_earned, last_round_coins, boss_explosion_timer, boss_blast_tick, split_screen
        nonlocal p1_kill_progress, p1_beam_ready, p1_mega_beam_timer, p1_overdrive_timer, p1_overdrive_cooldown
        nonlocal p2_kill_progress, p2_beam_ready, p2_mega_beam_timer, p2_overdrive_timer, p2_overdrive_cooldown
        cfg = get_diff_cfg()
        ship1.reset()
        ship2.reset()

        if multiplayer_mode:
            ship1.pos = glm.vec3(-3.2, 1.5, 21.0)
            ship1.vel = glm.vec3(-4.5, 0.0, 0.0)
            ship1.max_lives += cfg["bonus_lives"]
            ship1.lives = ship1.max_lives
            ship1.invuln = 2.5

            ship2.pos = glm.vec3(3.2, 1.5, 21.0)
            ship2.vel = glm.vec3(4.5, 0.0, 0.0)
            ship2.max_lives += cfg["bonus_lives"]
            ship2.lives = ship2.max_lives
            ship2.invuln = 2.5
            split_screen = True
        else:
            ship1.pos = glm.vec3(0.0, 1.5, 21.0)
            ship1.vel = glm.vec3(0.0, 0.0, 0.0)
            ship1.max_lives += cfg["bonus_lives"]
            ship1.lives = ship1.max_lives
            ship1.invuln = 2.5

            ship2.lives = 0
            split_screen = False

        p1_kill_progress = 0
        p1_beam_ready = False
        p1_mega_beam_timer = 0.0
        p1_overdrive_timer = 0.0
        p1_overdrive_cooldown = 0.0

        p2_kill_progress = 0
        p2_beam_ready = False
        p2_mega_beam_timer = 0.0
        p2_overdrive_timer = 0.0
        p2_overdrive_cooldown = 0.0

        creatures.clear()
        money_items.clear()
        bolts.clear()
        particles.clear()
        shockwaves.clear()
        boss_explosion_timer = 0.0
        boss_blast_tick = 0.0
        score = 0
        round_coins_earned = 0
        last_round_coins = 0
        level = 1
        combo_mult = 1
        combo_timer = 0.0
        current_fov = 64.0
        level_banner_timer = 2.6
        warp_stream_timer = 0.0
        hazard_pulse_timer = 3.6
        shake_timer = 0.0
        hit_flash = 0.0
        stream_timer = 0.0
        cam_pos = glm.vec3(0.0, 5.8, 30.0)
        setup_level(level)
        state = "PLAYING"

    def update_ship_controls(
        ps: PlayerShip,
        p_idx: int,
        turn_in: float,
        pitch_in: float,
        boost_held: bool,
        thrust_held: bool,
        brake_held: bool,
        fire_held: bool,
        is_od: bool,
        spd_mult: float,
        f_mult: float,
        bolt_source: str,
        step_dt: float,
    ) -> bool:
        ps.yaw += turn_in * (2.25 if is_od else 2.05) * (0.88 + 0.12 * spd_mult) * step_dt
        ps.pitch = max(-0.85, min(0.85, ps.pitch + pitch_in * 1.60 * step_dt))
        ps.roll += (-turn_in * 0.55 - ps.roll) * min(1.0, step_dt * 8.0)

        f_dir = ps.forward_dir()
        r_dir = ps.right_dir()
        boosting = (boost_held and ps.energy > 5.0) or is_od
        thrusting = thrust_held or boosting

        if boosting:
            if not is_od:
                ps.energy = max(0.0, ps.energy - 22.0 * step_dt)
            ps.vel += f_dir * (24.0 if is_od else 20.5) * spd_mult * step_dt
        else:
            ps.energy = min(100.0, ps.energy + 10.5 * step_dt)
            if thrusting:
                ps.vel += f_dir * 12.5 * spd_mult * step_dt
        if brake_held:
            ps.vel *= max(0.0, 1.0 - 3.4 * step_dt)

        apply_central_gravity(ps.pos, ps.vel, step_dt, strength_scale=1.15 + (level - 1) * 0.10)
        dist_center = glm.length(ps.pos)
        if dist_center < 8.5:
            ps.energy = min(100.0, ps.energy + 14.0 * step_dt)
        max_spd = (26.5 if is_od else 23.0) * (0.85 + 0.15 * spd_mult)
        cur_spd = glm.length(ps.vel)
        if cur_spd > max_spd:
            ps.vel = (ps.vel / cur_spd) * max_spd
        ps.pos += ps.vel * step_dt
        if dist_center > ARENA_LIMIT:
            ps.vel -= glm.normalize(ps.pos) * 14.0 * step_dt
        if dist_center < STAR_RADIUS + 0.55 and ps.invuln <= 0.0:
            push = glm.normalize(ps.pos) if dist_center > 0.01 else AXIS_Z
            ps.vel = push * 11.0
            damage_player(ps, p_idx=p_idx, invuln_duration=1.1, shake=0.36)

        if ps.invuln > 0.0:
            ps.invuln = max(0.0, ps.invuln - step_dt)
        if ps.fire_cooldown > 0.0:
            ps.fire_cooldown = max(0.0, ps.fire_cooldown - step_dt)
        if ps.pulse_cooldown > 0.0:
            ps.pulse_cooldown = max(0.0, ps.pulse_cooldown - step_dt)

        if fire_held and ps.fire_cooldown <= 0.0:
            cd = 0.09 if is_od else 0.13
            ps.fire_cooldown = max(0.055, cd / (0.85 + 0.15 * f_mult))
            b_spd = 45.0 * (0.9 + 0.1 * f_mult)
            b_vel = ps.vel + f_dir * b_spd
            bolts.append(LaserBolt(ps.pos + f_dir * 1.55 - r_dir * 0.78, b_vel, source=bolt_source))
            bolts.append(LaserBolt(ps.pos + f_dir * 1.55 + r_dir * 0.78, b_vel, source=bolt_source))
            sound.play_laser()

        return boosting

    setup_level(1)

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        dt = min(max(now - last_time, 0.0001), 0.04)
        last_time = now
        sound.update(dt)

        glfw.poll_events()

        up_now = glfw.get_key(window, glfw.KEY_UP) == glfw.PRESS
        down_now = glfw.get_key(window, glfw.KEY_DOWN) == glfw.PRESS
        left_now = glfw.get_key(window, glfw.KEY_LEFT) == glfw.PRESS
        right_now = glfw.get_key(window, glfw.KEY_RIGHT) == glfw.PRESS
        w_now = glfw.get_key(window, glfw.KEY_W) == glfw.PRESS
        s_now = glfw.get_key(window, glfw.KEY_S) == glfw.PRESS
        a_now = glfw.get_key(window, glfw.KEY_A) == glfw.PRESS
        d_now = glfw.get_key(window, glfw.KEY_D) == glfw.PRESS
        menu_up_now = up_now or w_now
        menu_down_now = down_now or s_now

        enter_now = (glfw.get_key(window, glfw.KEY_ENTER) == glfw.PRESS) or (glfw.get_key(window, glfw.KEY_KP_ENTER) == glfw.PRESS)
        esc_now = glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS
        m_now = glfw.get_key(window, glfw.KEY_M) == glfw.PRESS
        space_now = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
        p_now = glfw.get_key(window, glfw.KEY_P) == glfw.PRESS
        r_now = glfw.get_key(window, glfw.KEY_R) == glfw.PRESS
        f_now = glfw.get_key(window, glfw.KEY_F) == glfw.PRESS
        b_now = glfw.get_key(window, glfw.KEY_B) == glfw.PRESS
        x_now = glfw.get_key(window, glfw.KEY_X) == glfw.PRESS
        j_now = glfw.get_key(window, glfw.KEY_J) == glfw.PRESS
        k_now = glfw.get_key(window, glfw.KEY_K) == glfw.PRESS
        l_now = glfw.get_key(window, glfw.KEY_L) == glfw.PRESS
        g_now = glfw.get_key(window, glfw.KEY_G) == glfw.PRESS

        boss_sector = is_boss_sector(level)

        if g_now and not prev_g and multiplayer_mode:
            split_screen = not split_screen

        if state == "MENU":
            if menu_up_now and not prev_up:
                menu_idx = (menu_idx - 1) % menu_item_count
            if menu_down_now and not prev_down:
                menu_idx = (menu_idx + 1) % menu_item_count
            if m_now and not prev_m:
                multiplayer_mode = not multiplayer_mode
                split_screen = multiplayer_mode
            if (enter_now and not prev_enter) or (space_now and not prev_space):
                if menu_idx == 0:
                    start_new_game()
                elif menu_idx == 1:
                    multiplayer_mode = not multiplayer_mode
                    split_screen = multiplayer_mode
                elif menu_idx == 2:
                    difficulty_idx = DIFFICULTY_ORDER.index(difficulty) if difficulty in DIFFICULTY_ORDER else 2
                    state = "DIFFICULTY"
                elif menu_idx == 3:
                    ship_idx = next((i for i, s in enumerate(SHIP_CATALOG) if s["id"] == selected_ship_id), 0)
                    ship_status_msg = ""
                    state = "SHIP_SELECT"
                elif menu_idx == 4:
                    state = "HOW_TO_PLAY"
                elif menu_idx == 5:
                    top_results = load_top_results(limit=5)
                    state = "HIGH_SCORES"
                elif menu_idx == 6:
                    settings_idx = 0
                    state = "SETTINGS"
        elif state == "DIFFICULTY":
            if menu_up_now and not prev_up:
                difficulty_idx = (difficulty_idx - 1) % len(DIFFICULTY_ORDER)
            if menu_down_now and not prev_down:
                difficulty_idx = (difficulty_idx + 1) % len(DIFFICULTY_ORDER)
            if (enter_now and not prev_enter) or (space_now and not prev_space):
                difficulty = DIFFICULTY_ORDER[difficulty_idx]
                save_hangar_state(coins, selected_ship_id, unlocked_ship_ids, difficulty)
                state = "MENU"
            if (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"
        elif state == "SHIP_SELECT":
            if menu_up_now and not prev_up:
                ship_idx = (ship_idx - 1) % len(SHIP_CATALOG)
                ship_status_msg = ""
            if menu_down_now and not prev_down:
                ship_idx = (ship_idx + 1) % len(SHIP_CATALOG)
                ship_status_msg = ""
            if (enter_now and not prev_enter) or (space_now and not prev_space):
                cand = SHIP_CATALOG[ship_idx]
                if cand["id"] in unlocked_ship_ids:
                    selected_ship_id = cand["id"]
                    save_hangar_state(coins, selected_ship_id, unlocked_ship_ids, difficulty)
                    ship_status_msg = f"{cand['name']} EQUIPPED"
                elif coins >= cand["cost"]:
                    coins -= cand["cost"]
                    unlocked_ship_ids.add(cand["id"])
                    selected_ship_id = cand["id"]
                    save_hangar_state(coins, selected_ship_id, unlocked_ship_ids, difficulty)
                    ship_status_msg = f"UNLOCKED {cand['name']}"
                else:
                    ship_status_msg = f"NEED {cand['cost'] - coins} MORE COINS"
            if (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"
        elif state in ("HOW_TO_PLAY", "HIGH_SCORES"):
            if (esc_now and not prev_esc) or (enter_now and not prev_enter) or (m_now and not prev_m):
                state = "MENU"
        elif state == "SETTINGS":
            if menu_up_now and not prev_up:
                settings_idx = (settings_idx - 1) % 2
            if menu_down_now and not prev_down:
                settings_idx = (settings_idx + 1) % 2
            if enter_now and not prev_enter:
                if settings_idx == 0:
                    sound.set_enabled(not sound.enabled)
                else:
                    state = "MENU"
            if (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"
        elif state in ("PLAYING", "WARP_STREAM"):
            if (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"
            elif state == "PLAYING":
                if p_now and not prev_p:
                    state = "PAUSED"
                elif boss_explosion_timer <= 0.0:
                    if f_now and not prev_f:
                        trigger_shockwave_pulse(1, boss_sector)
                    if b_now and not prev_b:
                        fire_mega_beam(1, boss_sector)
                    if x_now and not prev_x:
                        trigger_overdrive_surge(1)
                    if multiplayer_mode:
                        if j_now and not prev_j:
                            trigger_shockwave_pulse(2, boss_sector)
                        if k_now and not prev_k:
                            fire_mega_beam(2, boss_sector)
                        if l_now and not prev_l:
                            trigger_overdrive_surge(2)
        elif state == "PAUSED":
            if p_now and not prev_p:
                state = "PLAYING"
            elif (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"
        elif state == "GAMEOVER":
            if r_now and not prev_r:
                start_new_game()
            elif (esc_now and not prev_esc) or (m_now and not prev_m):
                state = "MENU"

        prev_up = menu_up_now
        prev_down = menu_down_now
        prev_enter = enter_now
        prev_esc = esc_now
        prev_m = m_now
        prev_space = space_now
        prev_p = p_now
        prev_r = r_now
        prev_f = f_now
        prev_b = b_now
        prev_x = x_now
        prev_j = j_now
        prev_k = k_now
        prev_l = l_now
        prev_g = g_now

        cfg = get_diff_cfg()
        enemy_spd_mult = cfg["enemy_speed_mult"]
        fire_rate_mult = cfg["fire_rate_mult"]
        hp_mult = cfg["hp_mult"]

        active_spec = get_active_ship_spec()
        p2_spec = get_p2_ship_spec()
        fire_power = active_spec["fire_power"]
        speed_rating = active_spec["speed_rating"]
        fire_mult = fire_power / 4.0
        speed_mult = speed_rating / 5.0
        p2_fire_mult = p2_spec["fire_power"] / 4.0
        p2_speed_mult = p2_spec["speed_rating"] / 5.0

        theme = get_level_theme(level)
        backdrop = get_backdrop_palette(level, theme)

        if p1_overdrive_timer > 0.0:
            p1_overdrive_timer = max(0.0, p1_overdrive_timer - dt)
        if p1_overdrive_cooldown > 0.0:
            p1_overdrive_cooldown = max(0.0, p1_overdrive_cooldown - dt)
        if multiplayer_mode:
            if p2_overdrive_timer > 0.0:
                p2_overdrive_timer = max(0.0, p2_overdrive_timer - dt)
            if p2_overdrive_cooldown > 0.0:
                p2_overdrive_cooldown = max(0.0, p2_overdrive_cooldown - dt)
        else:
            p2_overdrive_timer = 0.0
            p2_overdrive_cooldown = 0.0

        p1_od = p1_overdrive_timer > 0.0
        p2_od = multiplayer_mode and (p2_overdrive_timer > 0.0)
        overdrive_active = p1_od or p2_od

        if p1_mega_beam_timer > 0.0:
            p1_mega_beam_timer = max(0.0, p1_mega_beam_timer - dt)
            if state == "PLAYING" and ship1.lives > 0:
                muzzle1, fwd1 = shooter_muzzle_point(ship1)
                apply_mega_beam_damage(muzzle1, fwd1, boss_sector_flag=boss_sector, p_idx=1)

        if multiplayer_mode and p2_mega_beam_timer > 0.0:
            p2_mega_beam_timer = max(0.0, p2_mega_beam_timer - dt)
            if state == "PLAYING" and ship2.lives > 0:
                muzzle2, fwd2 = shooter_muzzle_point(ship2)
                apply_mega_beam_damage(muzzle2, fwd2, boss_sector_flag=boss_sector, p_idx=2)

        for pl in planets:
            pl.angle += pl.speed * dt
            pl.spin += 0.75 * dt
            pl.moon_angle += 1.45 * dt

        if golden_star is not None and golden_star["active"]:
            golden_star["angle"] += golden_star["orbit_speed"] * dt
            golden_star["spin"] += 3.6 * dt
            golden_star["pos"].x = math.cos(golden_star["angle"]) * golden_star["orbit_radius"]
            golden_star["pos"].y = golden_star["base_y"] + math.sin(float(now) * 2.4) * 1.35
            golden_star["pos"].z = math.sin(golden_star["angle"]) * golden_star["orbit_radius"]

        for rl in relays:
            rl["angle"] += rl["orbit_speed"] * dt
            rl["spin"] += 2.4 * dt
            rl["pos"].x = math.cos(rl["angle"]) * rl["orbit_radius"]
            rl["pos"].z = math.sin(rl["angle"]) * rl["orbit_radius"]

        for mn in monoliths:
            mn["spin"] += 1.5 * dt

        for bc in beacons:
            bc["angle"] += bc["orbit_speed"] * dt
            bc["spin"] += 3.2 * dt
            bc["pos"].x = math.cos(bc["angle"]) * bc["orbit_radius"]
            bc["pos"].z = math.sin(bc["angle"]) * bc["orbit_radius"]

        active_ships = [(1, ship1), (2, ship2)] if multiplayer_mode else [(1, ship1)]

        for cl in cells[:]:
            cl["angle"] += cl["orbit_speed"] * dt
            cl["spin"] += 4.2 * dt
            cl["pos"].x = math.cos(cl["angle"]) * cl["orbit_radius"]
            cl["pos"].z = math.sin(cl["angle"]) * cl["orbit_radius"]
            if state == "PLAYING":
                picked = False
                for _, ps in active_ships:
                    if ps.lives > 0 and glm.length(ps.pos - cl["pos"]) < 2.2:
                        ps.energy = min(100.0, ps.energy + 22.0)
                        picked = True
                if picked:
                    add_score(240, overdrive_active)
                    award_coins(8)
                    shockwaves.append(Shockwave(cl["pos"], cl["color"], max_radius=6.0, duration=0.38))
                    cells.remove(cl)

        ref_ship = active_reference_ship()
        fwd = ref_ship.forward_dir()
        right = ref_ship.right_dir()

        boosting1 = False
        boosting2 = False

        if state == "WARP_STREAM":
            warp_stream_timer -= dt
            progress = 1.0 - max(0.0, warp_stream_timer / warp_stream_duration)
            target_river_pos = river_spine_point(min(0.68, progress * 0.76), river_origin, river_fwd, river_right)
            if multiplayer_mode:
                if ship1.lives > 0:
                    p1_target = target_river_pos - river_right * 2.8
                    ship1.pos += (p1_target - ship1.pos) * min(1.0, dt * 6.0)
                    ship1.roll = math.sin(progress * math.pi * 2.5) * 0.42
                if ship2.lives > 0:
                    p2_target = target_river_pos + river_right * 2.8
                    ship2.pos += (p2_target - ship2.pos) * min(1.0, dt * 6.0)
                    ship2.roll = -math.sin(progress * math.pi * 2.5) * 0.42
            elif ship1.lives > 0:
                ship1.pos += (target_river_pos - ship1.pos) * min(1.0, dt * 6.0)
                ship1.roll = math.sin(progress * math.pi * 2.5) * 0.42
            for rs in star_river:
                rs["u"] = (rs["u"] + rs["speed"] * dt) % 1.0
            if warp_stream_timer <= 0.0:
                ship1.roll = 0.0
                ship2.roll = 0.0
                finish_universe_stream()

        elif state == "PLAYING":
            if combo_timer > 0.0:
                combo_timer = max(0.0, combo_timer - dt)
                if combo_timer <= 0.0:
                    combo_mult = 1

            if level_banner_timer > 0.0:
                level_banner_timer = max(0.0, level_banner_timer - dt)

            if boss_explosion_timer > 0.0:
                boss_explosion_timer = max(0.0, boss_explosion_timer - dt)
                boss_blast_tick -= dt
                for _, ps in active_ships:
                    ps.vel *= max(0.0, 1.0 - 4.0 * dt)
                if boss_blast_tick <= 0.0:
                    boss_blast_tick = 0.22
                    shake_timer = max(shake_timer, 0.55)
                    hit_flash = max(hit_flash, 0.72)
                    _emit_boss_blast_wave(
                        boss_blast_pos,
                        random.choice(VIVID_PALETTE),
                        random.choice(VIVID_PALETTE),
                        scale_mult=1.80 if boss_explosion_timer < 1.5 else 1.40,
                    )
                if boss_explosion_timer <= 0.0:
                    start_universe_stream()
            else:
                hazard_pulse_timer -= dt
                if hazard_pulse_timer <= 0.0:
                    hazard_pulse_timer = max(1.8, 4.2 - level * 0.32)
                    shockwaves.append(Shockwave(ORIGIN_ZERO, theme["star"], max_radius=34.0, duration=1.4))

                if ship1.lives > 0:
                    if multiplayer_mode:
                        t1 = (1.0 if a_now else 0.0) - (1.0 if d_now else 0.0)
                        p_in1 = (1.0 if w_now else 0.0) - (1.0 if s_now else 0.0)
                    else:
                        # Single-player: Arrow keys (with WASD also supported)
                        t1 = (1.0 if (left_now or a_now) else 0.0) - (1.0 if (right_now or d_now) else 0.0)
                        p_in1 = (1.0 if (up_now or w_now) else 0.0) - (1.0 if (down_now or s_now) else 0.0)

                    boosting1 = update_ship_controls(
                        ship1,
                        p_idx=1,
                        turn_in=t1,
                        pitch_in=p_in1,
                        boost_held=(glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS),
                        thrust_held=(glfw.get_key(window, glfw.KEY_E) == glfw.PRESS),
                        brake_held=(glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS),
                        fire_held=space_now,
                        is_od=p1_od,
                        spd_mult=speed_mult,
                        f_mult=fire_mult,
                        bolt_source="player1",
                        step_dt=dt,
                    )

                if multiplayer_mode and ship2.lives > 0:
                    t2 = (1.0 if left_now else 0.0) - (1.0 if right_now else 0.0)
                    p_in2 = (1.0 if up_now else 0.0) - (1.0 if down_now else 0.0)
                    boost2_held = (
                        glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
                        or glfw.get_key(window, glfw.KEY_KP_ENTER) == glfw.PRESS
                    )
                    p2_fire_held = (
                        glfw.get_key(window, glfw.KEY_ENTER) == glfw.PRESS
                        or glfw.get_key(window, glfw.KEY_KP_0) == glfw.PRESS
                    )
                    boosting2 = update_ship_controls(
                        ship2,
                        p_idx=2,
                        turn_in=t2,
                        pitch_in=p_in2,
                        boost_held=boost2_held,
                        thrust_held=(glfw.get_key(window, glfw.KEY_KP_ADD) == glfw.PRESS),
                        brake_held=(glfw.get_key(window, glfw.KEY_KP_SUBTRACT) == glfw.PRESS),
                        fire_held=p2_fire_held,
                        is_od=p2_od,
                        spd_mult=p2_speed_mult,
                        f_mult=p2_fire_mult,
                        bolt_source="player2",
                        step_dt=dt,
                    )

                ref_ship = active_reference_ship()
                fwd = ref_ship.forward_dir()
                right = ref_ship.right_dir()

                if golden_star is not None and golden_star["active"]:
                    for _, ps in active_ships:
                        if ps.lives > 0 and glm.length(ps.pos - golden_star["pos"]) < 3.4:
                            collect_golden_star(ps)
                            break

                for rdr in raiders[:]:
                    rdr["strafe_timer"] -= dt * enemy_spd_mult
                    if rdr["strafe_timer"] <= 0.0:
                        rdr["strafe_timer"] = random.uniform(0.75, 1.75)
                        rdr["strafe_sign"] *= -1.0

                    nearest_p = None
                    r_dist = 9999.0
                    for p_i, ps in active_ships:
                        if ps.lives > 0:
                            dist_c = glm.length(ps.pos - rdr["pos"])
                            if dist_c < r_dist:
                                r_dist = dist_c
                                nearest_p = (p_i, ps)

                    if nearest_p is None:
                        continue
                    _, target_ps = nearest_p
                    to_p = target_ps.pos - rdr["pos"]
                    aim_r = glm.normalize(to_p) if r_dist > 0.01 else AXIS_Z
                    side_r = glm.normalize(glm.cross(aim_r, AXIS_Y))

                    desired_thrust = side_r * (rdr["strafe_sign"] * 13.0 * enemy_spd_mult)
                    if r_dist > 22.0:
                        desired_thrust += aim_r * 11.0 * enemy_spd_mult
                    elif r_dist < 10.0:
                        desired_thrust -= aim_r * 9.5 * enemy_spd_mult

                    rdr["vel"] += desired_thrust * dt
                    r_spd = glm.length(rdr["vel"])
                    max_r_spd = (15.5 + level * 1.1) * enemy_spd_mult
                    if r_spd > max_r_spd:
                        rdr["vel"] = (rdr["vel"] / r_spd) * max_r_spd
                    rdr["pos"] += rdr["vel"] * dt

                    if glm.length(rdr["pos"]) > ARENA_LIMIT - 2.0:
                        rdr["vel"] -= glm.normalize(rdr["pos"]) * 12.0 * dt
                    elif glm.length(rdr["pos"]) < STAR_RADIUS + 1.5:
                        rdr["vel"] += glm.normalize(rdr["pos"]) * 12.0 * dt

                    rdr["fire_timer"] -= dt * fire_rate_mult
                    if rdr["fire_timer"] <= 0.0 and r_dist < 48.0:
                        rdr["fire_timer"] = max(0.45, random.uniform(0.95, 1.65) - level * 0.10)
                        lead_pt = target_ps.pos + target_ps.vel * min(0.55, r_dist / 24.0)
                        shot_vec = lead_pt - rdr["pos"]
                        shot_dir = glm.normalize(shot_vec) if glm.length(shot_vec) > 0.01 else aim_r
                        shot_spd = (23.0 + level * 1.5) * (0.95 + 0.18 * enemy_spd_mult)
                        bolts.append(LaserBolt(rdr["pos"] + shot_dir * 1.1, shot_dir * shot_spd, source="enemy"))

                    for p_i, ps in active_ships:
                        if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(ps.pos - rdr["pos"]) < 1.35:
                            raiders.remove(rdr)
                            damage_player(ps, p_idx=p_i, invuln_duration=1.0, shake=0.35)
                            break

                for m_obj in mines[:]:
                    m_obj["spin"] += 3.4 * dt
                    nearest_m_dist = 9999.0
                    nearest_m_vec = ORIGIN_ZERO
                    for _, ps in active_ships:
                        if ps.lives > 0:
                            vec_c = ps.pos - m_obj["pos"]
                            dist_c = glm.length(vec_c)
                            if dist_c < nearest_m_dist:
                                nearest_m_dist = dist_c
                                nearest_m_vec = vec_c
                    if 0.1 < nearest_m_dist < 36.0:
                        m_obj["vel"] += glm.normalize(nearest_m_vec) * 6.8 * enemy_spd_mult * dt
                    if glm.length(m_obj["vel"]) > 12.0 * enemy_spd_mult:
                        m_obj["vel"] = glm.normalize(m_obj["vel"]) * (12.0 * enemy_spd_mult)
                    m_obj["pos"] += m_obj["vel"] * dt
                    if glm.length(m_obj["pos"]) > ARENA_LIMIT:
                        m_obj["vel"] = -glm.normalize(m_obj["pos"]) * 7.5
                    for p_i, ps in active_ships:
                        if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(ps.pos - m_obj["pos"]) < 1.65:
                            explode_box(m_obj["pos"], m_obj["color"])
                            mines.remove(m_obj)
                            damage_player(ps, p_idx=p_i, invuln_duration=1.0, shake=0.38)
                            break

                if not boss_sector:
                    stream_timer += dt
                    if stream_timer >= max(0.12, 0.28 - level * 0.02):
                        stream_timer = 0.0
                        if len(asteroids) < 38 + level * 6:
                            ast = spawn_orbiting_asteroid(level)
                            ast.hp = max(2, int(round(ast.hp * hp_mult)))
                            asteroids.append(ast)
                        if len(drones) < _target_drone_cap(level, difficulty, False):
                            drones.append(_scale_drone_for_difficulty(spawn_enemy_drone(level), level, cfg))
                        max_raiders = 8 + level + (4 if difficulty == "HARD" else (2 if difficulty == "MEDIUM" else 1))
                        if len(raiders) < max_raiders:
                            ang_r = random.uniform(0.0, math.tau)
                            rad_r = random.uniform(22.0, 34.0)
                            raiders.append({
                                "pos": glm.vec3(math.cos(ang_r) * rad_r, random.uniform(-2.4, 3.4), math.sin(ang_r) * rad_r),
                                "vel": glm.vec3(0.0, 0.0, 0.0),
                                "hp": max(3, int(round((3 + level // 2) * hp_mult))),
                                "fire_timer": random.uniform(0.55, 1.35),
                                "strafe_sign": -1.0 if random.random() < 0.5 else 1.0,
                                "strafe_timer": random.uniform(0.75, 1.75),
                                "color": random.choice(VIVID_PALETTE),
                                "trim": glm.vec3(1.00, 0.86, 0.22),
                            })

                for g in gates[:]:
                    g.angle += g.angular_speed * dt
                    g.spin += 1.2 * dt
                    if g.cooldown > 0.0:
                        g.cooldown = max(0.0, g.cooldown - dt)
                    else:
                        triggered_g = False
                        for _, ps in active_ships:
                            if ps.lives > 0 and glm.length(ps.pos - g.pos) < 2.4:
                                ps.energy = min(100.0, ps.energy + 30.0)
                                ps.vel += ps.forward_dir() * 6.0
                                triggered_g = True
                        if triggered_g:
                            g.cooldown = 3.5
                            add_score(250, overdrive_active)
                            award_coins(8)
                            shockwaves.append(Shockwave(g.pos, g.color, max_radius=6.5, duration=0.45))

                for ast in asteroids[:]:
                    apply_central_gravity(ast.pos, ast.vel, dt, strength_scale=1.08 + (level - 1) * 0.08)
                    ast.pos += ast.vel * dt
                    ast.rot += ast.rot_speed * dt

                    if glm.length(ast.pos) < STAR_RADIUS + ast.radius * 0.5 or glm.length(ast.pos) > ARENA_LIMIT + 14.0:
                        asteroids.remove(ast)
                        new_ast = spawn_orbiting_asteroid(level)
                        new_ast.hp = max(2, int(round(new_ast.hp * hp_mult)))
                        asteroids.append(new_ast)
                        continue

                    hit_ast = False
                    for p_i, ps in active_ships:
                        if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(ps.pos - ast.pos) < (ast.radius + 0.72):
                            explode_box(ast.pos, ast.color)
                            asteroids.remove(ast)
                            new_ast = spawn_orbiting_asteroid(level)
                            new_ast.hp = max(2, int(round(new_ast.hp * hp_mult)))
                            asteroids.append(new_ast)
                            damage_player(ps, p_idx=p_i, invuln_duration=1.0, shake=0.34)
                            hit_ast = True
                            break
                    if hit_ast:
                        continue

                magnet_r = 22.0 if overdrive_active else 15.0
                for cr in creatures[:]:
                    cr.phase += 4.5 * dt
                    cr.life -= dt
                    nearest_c_ps = None
                    dist_s = 9999.0
                    to_ship = ORIGIN_ZERO
                    for _, ps in active_ships:
                        if ps.lives > 0:
                            vec_s = ps.pos - cr.pos
                            d_s = glm.length(vec_s)
                            if d_s < dist_s:
                                dist_s = d_s
                                to_ship = vec_s
                                nearest_c_ps = ps
                    if nearest_c_ps is not None and dist_s < magnet_r and dist_s > 0.01:
                        cr.vel += glm.normalize(to_ship) * 16.5 * dt
                    cr.vel *= max(0.0, 1.0 - 1.4 * dt)
                    cr.pos += cr.vel * dt + glm.vec3(0.0, math.sin(cr.phase) * 1.1 * dt, 0.0)
                    if nearest_c_ps is not None and dist_s < 1.85:
                        add_score(200, overdrive_active)
                        award_coins(6)
                        nearest_c_ps.energy = min(100.0, nearest_c_ps.energy + 12.0)
                        creatures.remove(cr)
                    elif cr.life <= 0.0:
                        creatures.remove(cr)

                for m_item in money_items[:]:
                    m_item.spin += 4.0 * dt
                    m_item.bob_phase += 3.8 * dt
                    m_item.life -= dt
                    nearest_m_ps = None
                    dist_s = 9999.0
                    to_ship = ORIGIN_ZERO
                    for _, ps in active_ships:
                        if ps.lives > 0:
                            vec_s = ps.pos - m_item.pos
                            d_s = glm.length(vec_s)
                            if d_s < dist_s:
                                dist_s = d_s
                                to_ship = vec_s
                                nearest_m_ps = ps
                    if nearest_m_ps is not None and dist_s < magnet_r and dist_s > 0.01:
                        m_item.vel += glm.normalize(to_ship) * 18.5 * dt
                    m_item.vel *= max(0.0, 1.0 - 1.6 * dt)
                    m_item.pos += m_item.vel * dt + glm.vec3(0.0, math.cos(m_item.bob_phase) * 1.0 * dt, 0.0)
                    if nearest_m_ps is not None and dist_s < 1.95:
                        add_score(m_item.value, overdrive_active)
                        award_coins(max(8, m_item.value // 18))
                        nearest_m_ps.energy = min(100.0, nearest_m_ps.energy + 8.0)
                        money_items.remove(m_item)
                    elif m_item.life <= 0.0:
                        money_items.remove(m_item)

                if boss is not None:
                    boss["spin"] += 2.8 * dt
                    b_dist = 9999.0
                    to_p_boss = ORIGIN_ZERO
                    for _, ps in active_ships:
                        if ps.lives > 0:
                            vec_b = ps.pos - boss["pos"]
                            d_b = glm.length(vec_b)
                            if d_b < b_dist:
                                b_dist = d_b
                                to_p_boss = vec_b
                    if b_dist < 9000.0:
                        if b_dist > 12.5 and b_dist > 0.01:
                            boss["vel"] += glm.normalize(to_p_boss) * 10.5 * enemy_spd_mult * dt
                        else:
                            strafe = glm.vec3(-to_p_boss.z, 0.0, to_p_boss.x)
                            if glm.length(strafe) > 0.01:
                                boss["vel"] += glm.normalize(strafe) * 12.5 * enemy_spd_mult * dt
                    max_b_spd = 16.5 * enemy_spd_mult
                    if glm.length(boss["vel"]) > max_b_spd:
                        boss["vel"] = glm.normalize(boss["vel"]) * max_b_spd
                    boss["pos"] += boss["vel"] * dt

                    if glm.length(boss["pos"]) < STAR_RADIUS + 4.0:
                        away = glm.normalize(boss["pos"]) if glm.length(boss["pos"]) > 0.01 else glm.vec3(0.0, 0.0, -1.0)
                        boss["pos"] = away * (STAR_RADIUS + 4.0)
                        boss["vel"] = away * 10.5 * enemy_spd_mult

                    boss["deploy_timer"] -= dt * fire_rate_mult
                    if boss["deploy_timer"] <= 0.0:
                        boss["deploy_timer"] = max(1.6, 3.6 - level * 0.14)
                        max_escorts = _target_drone_cap(level, difficulty, True)
                        if len(drones) < max_escorts:
                            for side_m in (-1.0, 0.0, 1.0):
                                escort = _scale_drone_for_difficulty(spawn_enemy_drone(level), level, cfg)
                                escort.pos = boss["pos"] + glm.vec3(side_m * 4.5, 0.0, 0.0)
                                escort.vel = glm.vec3(side_m * 9.5 * enemy_spd_mult, 0.0, 6.5 * enemy_spd_mult)
                                drones.append(escort)
                            shockwaves.append(Shockwave(boss["pos"], boss["ring_col"], max_radius=11.5, duration=0.55))

                    boss["fire_timer"] -= dt * fire_rate_mult
                    if boss["fire_timer"] <= 0.0 and b_dist < 65.0:
                        boss["fire_timer"] = max(0.42, 0.98 - level * 0.05)
                        aim_b = glm.normalize(to_p_boss) if b_dist > 0.01 else AXIS_Z
                        side_b = glm.normalize(glm.cross(aim_b, AXIS_Y))
                        bolt_b_spd = 28.5 * (0.95 + 0.18 * enemy_spd_mult)
                        for spread in (-0.48, -0.24, 0.0, 0.24, 0.48):
                            shot_dir = glm.normalize(aim_b + side_b * spread)
                            bolts.append(LaserBolt(boss["pos"] + shot_dir * 3.4, shot_dir * bolt_b_spd, source="enemy"))

                    for p_i, ps in active_ships:
                        if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(ps.pos - boss["pos"]) < 4.5:
                            damage_player(ps, p_idx=p_i, invuln_duration=1.0, shake=0.38)

                for drone in drones[:]:
                    apply_central_gravity(drone.pos, drone.vel, dt, strength_scale=1.05 + (level - 1) * 0.08)
                    p_dist = 9999.0
                    to_player = ORIGIN_ZERO
                    for _, ps in active_ships:
                        if ps.lives > 0:
                            vec_p = ps.pos - drone.pos
                            d_p = glm.length(vec_p)
                            if d_p < p_dist:
                                p_dist = d_p
                                to_player = vec_p
                    if p_dist < 9000.0 and p_dist > 0.1:
                        drone.vel += glm.normalize(to_player) * (8.8 + level * 0.95) * enemy_spd_mult * dt
                    d_spd = glm.length(drone.vel)
                    max_d_spd = (15.5 + level * 1.25) * enemy_spd_mult
                    if d_spd > max_d_spd:
                        drone.vel = (drone.vel / d_spd) * max_d_spd
                    drone.pos += drone.vel * dt
                    drone.spin += 3.2 * dt

                    if glm.length(drone.pos) < STAR_RADIUS + 0.6:
                        add_score(400, overdrive_active)
                        money_items.append(spawn_flying_money(drone.pos, value=250))
                        drones.remove(drone)
                        continue

                    drone.fire_timer -= dt * fire_rate_mult
                    if drone.fire_timer <= 0.0 and p_dist < 46.0:
                        drone.fire_timer = max(0.50, random.uniform(1.00, 1.80) - level * 0.11)
                        aim = glm.normalize(to_player)
                        bolts.append(
                            LaserBolt(
                                drone.pos + aim * 1.0,
                                drone.vel + aim * ((21.5 + level * 1.5) * (0.95 + 0.18 * enemy_spd_mult)),
                                source="enemy",
                            )
                        )

                    hit_d = False
                    for p_i, ps in active_ships:
                        if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(ps.pos - drone.pos) < 1.35:
                            drones.remove(drone)
                            damage_player(ps, p_idx=p_i, invuln_duration=1.0, shake=0.35)
                            hit_d = True
                            break
                    if hit_d:
                        continue

                for b in bolts[:]:
                    b.pos += b.vel * dt
                    b.life -= dt
                    if b.life <= 0.0 or glm.length(b.pos) < STAR_RADIUS:
                        bolts.remove(b)
                        continue

                    if b.source in ("player1", "player2"):
                        p_idx = 2 if (b.source == "player2" and multiplayer_mode) else 1
                        p_od = p2_od if p_idx == 2 else p1_od
                        p_fmult = p2_fire_mult if p_idx == 2 else fire_mult
                        dmg = (2 if p_od else 1) * max(1, int(round(p_fmult * 0.85)))
                        hit_something = False

                        if boss is not None and glm.length(b.pos - boss["pos"]) < 4.3:
                            boss["hp"] -= dmg
                            hit_something = True
                            if boss["hp"] <= 0:
                                bolts.remove(b)
                                handle_boss_defeated()
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for rdr in raiders[:]:
                            if glm.length(b.pos - rdr["pos"]) < 1.25:
                                rdr["hp"] -= dmg
                                hit_something = True
                                spawn_explosion(b.pos, rdr["color"], count=6, speed=5.5)
                                if rdr["hp"] <= 0:
                                    destroy_raider(rdr, p_idx)
                                    raiders.remove(rdr)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for m_obj in mines[:]:
                            if glm.length(b.pos - m_obj["pos"]) < 1.25:
                                m_obj["hp"] -= dmg
                                hit_something = True
                                if m_obj["hp"] <= 0:
                                    destroy_mine(m_obj, p_idx)
                                    mines.remove(m_obj)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for bc in beacons[:]:
                            if glm.length(b.pos - bc["pos"]) < 1.35:
                                bc["hp"] -= dmg
                                hit_something = True
                                if bc["hp"] <= 0:
                                    destroy_beacon(bc, p_idx)
                                    beacons.remove(bc)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        if not boss_sector:
                            for pl in planets:
                                if getattr(pl, "alive", True) and glm.length(b.pos - pl.pos) < (pl.radius + 0.45):
                                    pl.hp -= dmg
                                    hit_something = True
                                    spawn_explosion(b.pos, pl.color, count=6, speed=5.0)
                                    if pl.hp <= 0:
                                        destroy_planet(pl, p_idx)
                                    break
                            if hit_something:
                                bolts.remove(b)
                                continue

                            for g in gates[:]:
                                if glm.length(b.pos - g.pos) < 2.2:
                                    g.hp -= dmg
                                    hit_something = True
                                    spawn_explosion(b.pos, g.color, count=6, speed=5.0)
                                    if g.hp <= 0:
                                        destroy_gate(g, p_idx)
                                        gates.remove(g)
                                    break
                            if hit_something:
                                bolts.remove(b)
                                continue

                        for rl in relays[:]:
                            if glm.length(b.pos - rl["pos"]) < 1.4:
                                rl["hp"] -= dmg
                                hit_something = True
                                spawn_explosion(b.pos, rl["color"], count=6, speed=5.0)
                                if rl["hp"] <= 0:
                                    destroy_relay(rl, p_idx)
                                    relays.remove(rl)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for mn in monoliths[:]:
                            if glm.length(b.pos - mn["pos"]) < 1.55:
                                mn["hp"] -= dmg
                                hit_something = True
                                spawn_explosion(b.pos, mn["color"], count=6, speed=5.0)
                                if mn["hp"] <= 0:
                                    destroy_monolith(mn, p_idx)
                                    monoliths.remove(mn)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for ast in asteroids[:]:
                            if glm.length(b.pos - ast.pos) < ast.radius + 0.42:
                                ast.hp -= dmg
                                hit_something = True
                                if ast.hp <= 0:
                                    add_score(100, overdrive_active)
                                    award_coins(4)
                                    register_kill(p_idx, True)
                                    pop_loot_from_box(ast.pos)
                                    explode_box(ast.pos, ast.color)
                                    asteroids.remove(ast)
                                    new_ast = spawn_orbiting_asteroid(level)
                                    new_ast.hp = max(2, int(round(new_ast.hp * hp_mult)))
                                    asteroids.append(new_ast)
                                break
                        if hit_something:
                            bolts.remove(b)
                            continue

                        for drone in drones[:]:
                            if glm.length(b.pos - drone.pos) < 1.15:
                                drone.hp -= dmg
                                if drone.hp <= 0:
                                    add_score(300, overdrive_active)
                                    award_coins(10)
                                    register_kill(p_idx, True)
                                    money_items.append(spawn_flying_money(drone.pos, value=200))
                                    spawn_explosion(drone.pos, drone.color, count=10, speed=7.0)
                                    drones.remove(drone)
                                bolts.remove(b)
                                break
                    else:
                        hit_player_bolt = False
                        for p_i, ps in active_ships:
                            if ps.lives > 0 and ps.invuln <= 0.0 and glm.length(b.pos - ps.pos) < 0.85:
                                bolts.remove(b)
                                damage_player(ps, p_idx=p_i, invuln_duration=0.95, shake=0.28)
                                hit_player_bolt = True
                                break
                        if hit_player_bolt:
                            continue

                if state == "PLAYING":
                    if boss_sector:
                        if boss is None and sector_destroyed >= sector_quota:
                            start_universe_stream()
                    elif sector_destroyed >= sector_quota and not drones and not raiders:
                        start_universe_stream()

                best_score = max(best_score, score)

        for sw in shockwaves[:]:
            sw.age += dt
            if sw.age >= sw.duration:
                shockwaves.remove(sw)

        for pt in particles[:]:
            pt.pos += pt.vel * dt
            pt.life -= dt
            if pt.life <= 0.0:
                particles.remove(pt)

        if shake_timer > 0.0:
            shake_timer = max(0.0, shake_timer - dt)
        if hit_flash > 0.0:
            hit_flash = max(0.0, hit_flash - dt * 2.4)

        two_p_now = is_two_player_active()
        any_beam = (p1_mega_beam_timer > 0.0) or (two_p_now and p2_mega_beam_timer > 0.0)
        any_boost = boosting1 or (two_p_now and boosting2)
        target_fov = 78.0 if (any_boost or any_beam or overdrive_active or state == "WARP_STREAM" or boss_explosion_timer > 0.0) else 64.0
        current_fov += (target_fov - current_fov) * min(1.0, dt * 8.5)

        if boss_explosion_timer > 0.0:
            to_blast = boss_blast_pos - ref_ship.pos
            dist_blast = glm.length(to_blast)
            look_dir = (to_blast / dist_blast) if dist_blast > 0.01 else fwd
            desired_cam = boss_blast_pos - look_dir * 26.0 + glm.vec3(0.0, 9.5, 0.0)
            cam_pos += (desired_cam - cam_pos) * min(1.0, dt * 4.5)
        else:
            if two_p_now and ship1.lives > 0 and ship2.lives > 0:
                mid = (ship1.pos + ship2.pos) * 0.5
                spread = glm.length(ship1.pos - ship2.pos)
                desired_cam = mid - fwd * (8.5 + min(18.0, spread * 0.55)) + glm.vec3(0.0, 3.2 + spread * 0.12, 0.0)
            else:
                desired_cam = ref_ship.pos - fwd * 7.4 + glm.vec3(0.0, 2.5, 0.0)
            cam_pos += (desired_cam - cam_pos) * min(1.0, dt * 7.5)

        render_cam = glm.vec3(cam_pos)
        if shake_timer > 0.0:
            shake_amp = 0.55 if boss_explosion_timer > 0.0 else 0.24
            render_cam += glm.vec3(
                random.uniform(-shake_amp, shake_amp),
                random.uniform(-shake_amp, shake_amp),
                random.uniform(-shake_amp, shake_amp),
            )

        rf_cross = glm.cross(right, fwd)
        cam_up_dir = glm.normalize(rf_cross) if glm.length(rf_cross) > 0.001 else AXIS_Y
        proximity_warnings = (
            _compute_proximity_warnings(
                ref_ship.pos,
                right,
                cam_up_dir,
                bolts,
                raiders,
                drones,
                asteroids,
                boss,
                planets=planets if not boss_sector else None,
                gates=gates if not boss_sector else None,
                relays=relays,
                monoliths=monoliths,
                mines=mines,
                beacons=beacons,
                star_radius=STAR_RADIUS,
            )
            if state == "PLAYING" and boss_explosion_timer <= 0.0
            else []
        )

        sector_label = f"BOSS SECTOR - {theme['name']}" if boss_sector else theme["name"]
        mode_tag = "2P SPLIT" if (multiplayer_mode and split_screen) else ("2P" if multiplayer_mode else "1P")
        glfw.set_window_title(
            window,
            f"SOLARIS [{state}] | {mode_tag} | difficulty {difficulty} | mode: {active_spec['name']} | Lvl {level}: {sector_label} | Cleared {sector_destroyed}/{sector_quota} | Score {score} | Coins {coins}",
        )

        fb_w, fb_h = glfw.get_framebuffer_size(window)
        if fb_h == 0:
            fb_h = 1

        bg = theme["bg"]
        glDisable(GL_SCISSOR_TEST)
        glViewport(0, 0, fb_w, fb_h)
        glClearColor(bg.x, bg.y, bg.z, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        def render_world_pass(vp_x: int, vp_y: int, vp_w: int, vp_h: int, cam_p: glm.vec3, look_t: glm.vec3):
            if vp_w <= 0 or vp_h <= 0:
                return
            glViewport(vp_x, vp_y, vp_w, vp_h)
            if glIsEnabled(GL_SCISSOR_TEST):
                glScissor(vp_x, vp_y, vp_w, vp_h)
            glClear(GL_DEPTH_BUFFER_BIT)
            v_mat = glm.lookAt(cam_p, look_t, AXIS_Y)
            p_mat = glm.perspective(glm.radians(current_fov), vp_w / vp_h, 0.1, 260.0)

            glUseProgram(unlit_prog)
            unlit.mat4("view", v_mat)
            unlit.mat4("projection", p_mat)
            unlit.float("uTime", float(now))

            glDepthMask(GL_FALSE)
            unlit.int("uMode", 2)
            unlit.mat4("model", glm.translate(MAT4_IDENTITY, cam_p))
            unlit.vec4("uColor", glm.vec4(backdrop["sky"], 1.0))
            sky_mesh.draw()
            glDepthMask(GL_TRUE)

            unlit.int("uMode", 3)
            for s_pos, s_scale, s_tint in starfield:
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, s_pos), glm.vec3(s_scale)))
                unlit.vec4("uColor", glm.vec4(s_tint, 0.96))
                cube_mesh.draw()

            if state == "WARP_STREAM":
                for step_i in range(24):
                    u_sp = step_i / 23.0
                    sp_pt = river_spine_point(u_sp, river_origin, river_fwd, river_right)
                    next_pt = river_spine_point(min(1.0, u_sp + 0.02), river_origin, river_fwd, river_right)
                    tang = glm.normalize(next_pt - sp_pt) if glm.length(next_pt - sp_pt) > 0.001 else river_fwd
                    s_vec = glm.normalize(glm.cross(tang, AXIS_Y))
                    u_vec = glm.cross(s_vec, tang)
                    helix_r = 6.2 * (1.0 - 0.35 * u_sp)
                    phase = u_sp * math.pi * 4.5 + float(now) * 4.5

                    for strand_idx, sign_h in enumerate((-1.0, 1.0)):
                        p_h = phase + strand_idx * math.pi
                        h_pos = sp_pt + s_vec * (math.cos(p_h) * helix_r * sign_h) + u_vec * (math.sin(p_h) * helix_r)
                        h_col = glm.vec3(0.20, 1.00, 1.0) if strand_idx == 0 else glm.vec3(1.0, 0.28, 0.84)
                        unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, h_pos), glm.vec3(0.58)))
                        unlit.vec4("uColor", glm.vec4(h_col, 0.92))
                        cube_mesh.draw()

                for rs in star_river:
                    u = rs["u"]
                    center_pt = river_spine_point(u, river_origin, river_fwd, river_right)
                    next_pt = river_spine_point(min(1.0, u + 0.02), river_origin, river_fwd, river_right)
                    tangent = glm.normalize(next_pt - center_pt) if glm.length(next_pt - center_pt) > 0.001 else river_fwd
                    side_vec = glm.normalize(glm.cross(tangent, AXIS_Y))
                    up_vec = glm.cross(side_vec, tangent)
                    taper = 1.0 - 0.55 * u
                    star_pos = center_pt + side_vec * (rs["lat"] * taper) + up_vec * (rs["vert"] * taper)
                    streak_scale = glm.vec3(rs["size"] * 0.75, rs["size"] * 0.75, rs["size"] * 3.4)
                    unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, star_pos), streak_scale))
                    unlit.vec4("uColor", glm.vec4(rs["color"], 0.96))
                    cube_mesh.draw()

            unlit.int("uMode", 0)

            if boss_explosion_timer > 0.0:
                elapsed_b = max(0.0, BOSS_EXPLOSION_DURATION - boss_explosion_timer)
                fade_b = max(0.0, min(1.0, boss_explosion_timer / 1.4))
                pulse_b = 1.0 + 0.22 * math.sin(float(now) * 14.0)
                core_r = (2.4 + min(11.5, elapsed_b * 2.4)) * pulse_b
                shell_r = core_r * 1.45
                cycle_col = VIVID_PALETTE[int(float(now) * 7.0) % len(VIVID_PALETTE)]

                unlit.int("uMode", 1)
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, boss_blast_pos), glm.vec3(shell_r)))
                unlit.vec4("uColor", glm.vec4(cycle_col, 0.42 * fade_b))
                sphere_mesh.draw()

                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, boss_blast_pos), glm.vec3(core_r)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.95, 0.65, 0.85 * fade_b))
                sphere_mesh.draw()
                unlit.int("uMode", 0)

                for ray_i in range(8):
                    ang_ray = ray_i * (math.tau / 8.0) + float(now) * 1.8
                    ray_dir = glm.normalize(glm.vec3(math.cos(ang_ray), math.sin(ang_ray * 0.7) * 0.55, math.sin(ang_ray)))
                    ray_len = (16.0 + elapsed_b * 3.5) * fade_b
                    ray_center = boss_blast_pos + ray_dir * (ray_len * 0.5)
                    ryaw = math.atan2(ray_dir.x, ray_dir.z)
                    rpitch = -math.asin(max(-0.999, min(0.999, ray_dir.y)))
                    rm = glm.translate(MAT4_IDENTITY, ray_center)
                    rm = glm.rotate(rm, ryaw, AXIS_Y)
                    rm = glm.rotate(rm, -rpitch, AXIS_X)
                    unlit.mat4("model", glm.scale(rm, glm.vec3(0.75 * fade_b, 0.75 * fade_b, ray_len)))
                    unlit.vec4("uColor", glm.vec4(VIVID_PALETTE[ray_i % len(VIVID_PALETTE)], 0.78 * fade_b))
                    cube_mesh.draw()

            if golden_star is not None and golden_star["active"] and state not in ("MENU", "GAMEOVER"):
                pulse = 1.0 + 0.16 * math.sin(float(now) * 6.0)
                gs_base = glm.rotate(glm.translate(MAT4_IDENTITY, golden_star["pos"]), golden_star["spin"], glm.vec3(0.3, 1.0, 0.4))
                unlit.mat4("model", glm.scale(gs_base, glm.vec3(1.55 * pulse)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.88, 0.16, 1.0))
                creature_mesh.draw()
                unlit.mat4("model", glm.scale(gs_base, glm.vec3(2.45 * pulse, 2.45 * pulse, 1.0)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.94, 0.35, 0.92))
                ring_mesh.draw()
                ring_tilt = glm.rotate(gs_base, math.pi * 0.42, AXIS_X)
                unlit.mat4("model", glm.scale(ring_tilt, glm.vec3(2.15, 2.15, 1.0)))
                unlit.vec4("uColor", glm.vec4(0.32, 1.0, 0.72, 0.78))
                ring_mesh.draw()
                spire_pos = golden_star["pos"] + glm.vec3(0.0, 2.6, 0.0)
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, spire_pos), glm.vec3(0.24, 5.2, 0.24)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.90, 0.28, 0.45))
                cube_mesh.draw()

            for rl in relays:
                r_ring = glm.rotate(glm.translate(MAT4_IDENTITY, rl["pos"]), rl["spin"], AXIS_Y)
                unlit.mat4("model", glm.scale(r_ring, glm.vec3(1.75, 1.75, 1.0)))
                unlit.vec4("uColor", glm.vec4(rl["color"], 0.88))
                ring_mesh.draw()

            for bc in beacons:
                b_ring = glm.rotate(glm.translate(MAT4_IDENTITY, bc["pos"]), bc["spin"], AXIS_Z)
                unlit.mat4("model", glm.scale(b_ring, glm.vec3(1.55, 1.55, 1.0)))
                unlit.vec4("uColor", glm.vec4(bc["color"], 0.90))
                ring_mesh.draw()

            for cl in cells:
                c_m = glm.rotate(glm.translate(MAT4_IDENTITY, cl["pos"]), cl["spin"], glm.vec3(0.4, 1.0, 0.2))
                unlit.mat4("model", glm.scale(c_m, glm.vec3(0.75)))
                unlit.vec4("uColor", glm.vec4(cl["color"], 0.98))
                creature_mesh.draw()

            for m_obj in mines:
                m_ring = glm.rotate(glm.translate(MAT4_IDENTITY, m_obj["pos"]), m_obj["spin"], AXIS_X)
                unlit.mat4("model", glm.scale(m_ring, glm.vec3(1.35, 1.35, 1.0)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.22, 0.56, 0.90))
                ring_mesh.draw()

            beam_sources = [(1, ship1, p1_mega_beam_timer)]
            if multiplayer_mode:
                beam_sources.append((2, ship2, p2_mega_beam_timer))

            for _, ps_b, m_timer in beam_sources:
                if m_timer > 0.0 and ps_b.lives > 0 and state != "GAMEOVER":
                    fade = min(1.0, m_timer / mega_beam_duration)
                    muzzle_now, b_fwd = shooter_muzzle_point(ps_b)
                    beam_len = 64.0
                    beam_center = muzzle_now + b_fwd * (beam_len * 0.5)
                    byaw = math.atan2(b_fwd.x, b_fwd.z)
                    bpitch = -math.asin(max(-0.999, min(0.999, b_fwd.y)))
                    bm = glm.translate(MAT4_IDENTITY, beam_center)
                    bm = glm.rotate(bm, byaw, AXIS_Y)
                    bm = glm.rotate(bm, -bpitch, AXIS_X)
                    unlit.mat4("model", glm.scale(bm, glm.vec3(3.1 * fade, 3.1 * fade, beam_len)))
                    unlit.vec4("uColor", glm.vec4(1.0, 0.35, 0.90, 0.65 * fade))
                    cube_mesh.draw()
                    unlit.mat4("model", glm.scale(bm, glm.vec3(1.15 * fade, 1.15 * fade, beam_len)))
                    unlit.vec4("uColor", glm.vec4(0.65, 1.0, 1.0, 0.95 * fade))
                    cube_mesh.draw()

            if boss is not None:
                b_ring_m = glm.rotate(glm.translate(MAT4_IDENTITY, boss["pos"]), boss["spin"], glm.vec3(0.4, 1.0, 0.2))
                unlit.mat4("model", glm.scale(b_ring_m, glm.vec3(5.6, 5.6, 1.0)))
                unlit.vec4("uColor", glm.vec4(boss["ring_col"], 0.85))
                ring_mesh.draw()

            for cr in creatures:
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, cr.pos), glm.vec3(0.85)))
                unlit.vec4("uColor", glm.vec4(cr.color, 0.98))
                creature_mesh.draw()

            for m_item in money_items:
                m = glm.rotate(glm.translate(MAT4_IDENTITY, m_item.pos), m_item.spin, glm.vec3(0.0, 1.0, 0.35))
                unlit.mat4("model", glm.scale(m, glm.vec3(1.25)))
                unlit.vec4("uColor", glm.vec4(1.0, 0.86, 0.16, 0.98))
                money_mesh.draw()

            for sw in shockwaves:
                t_norm = sw.age / sw.duration
                rad = 0.8 + t_norm * sw.max_radius
                alpha = max(0.0, (1.0 - t_norm) * 0.90)
                m = glm.rotate(glm.translate(MAT4_IDENTITY, sw.pos), math.pi * 0.5, AXIS_X)
                unlit.mat4("model", glm.scale(m, glm.vec3(rad, rad, 1.0)))
                unlit.vec4("uColor", glm.vec4(sw.color, alpha))
                ring_mesh.draw()

            unlit.int("uMode", 1)
            star_m = glm.scale(glm.rotate(MAT4_IDENTITY, float(now * 0.35), AXIS_Y), glm.vec3(STAR_RADIUS))
            unlit.mat4("model", star_m)
            unlit.vec4("uColor", glm.vec4(theme["star"], 1.0))
            sphere_mesh.draw()
            unlit.int("uMode", 0)

            for b in bolts:
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, b.pos), glm.vec3(0.26, 0.26, 1.55)))
                if b.source == "player1":
                    unlit.vec4("uColor", glm.vec4(0.16, 1.00, 1.00, 1.0))
                elif b.source == "player2" and multiplayer_mode:
                    unlit.vec4("uColor", glm.vec4(1.00, 0.86, 0.22, 1.0))
                else:
                    unlit.vec4("uColor", glm.vec4(1.00, 0.22, 0.42, 1.0))
                cube_mesh.draw()

            for pt in particles:
                alpha = max(0.0, pt.life / pt.max_life)
                unlit.mat4("model", glm.scale(glm.translate(MAT4_IDENTITY, pt.pos), glm.vec3(pt.size)))
                unlit.vec4("uColor", glm.vec4(pt.color, alpha))
                cube_mesh.draw()

            glUseProgram(lit_prog)
            lit.mat4("view", v_mat)
            lit.mat4("projection", p_mat)
            lit.vec3("lightPos", ORIGIN_ZERO)
            lit.vec3("lightColor", theme["star"])
            lit.vec3("shipLightPos", ref_ship.pos)
            lit.vec3("shipLightColor", theme["accent"])
            lit.vec3("viewPos", cam_p)
            lit.float("uHitFlash", hit_flash)
            lit.int("diffuseMap", 0)
            lit.int("specularMap", 1)

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, hull_diff)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, hull_spec)
            lit.float("uShininess", 48.0)
            lit.float("uEmissive", 0.22)

            if not boss_sector:
                for pl in planets:
                    if not getattr(pl, "alive", True):
                        continue
                    lit.vec3("uTint", pl.color)
                    pm = glm.scale(glm.rotate(glm.translate(MAT4_IDENTITY, pl.pos), pl.spin, AXIS_Y), glm.vec3(pl.radius))
                    lit.mat4("model", pm)
                    sphere_mesh.draw()

            for rl in relays:
                rl_m = glm.rotate(glm.translate(MAT4_IDENTITY, rl["pos"]), rl["spin"], AXIS_Y)
                lit.vec3("uTint", rl["color"])
                lit.float("uEmissive", 0.46)
                lit.mat4("model", glm.scale(rl_m, glm.vec3(0.95, 1.45, 0.95)))
                cube_mesh.draw()

            for bc in beacons:
                bc_m = glm.rotate(glm.translate(MAT4_IDENTITY, bc["pos"]), bc["spin"], AXIS_Y)
                lit.vec3("uTint", bc["color"])
                lit.float("uEmissive", 0.50)
                lit.mat4("model", glm.scale(bc_m, glm.vec3(0.85, 1.65, 0.85)))
                cube_mesh.draw()

            for m_obj in mines:
                m_m = glm.rotate(glm.translate(MAT4_IDENTITY, m_obj["pos"]), m_obj["spin"], glm.vec3(0.5, 1.0, 0.5))
                lit.vec3("uTint", m_obj["color"])
                lit.float("uEmissive", 0.52)
                lit.mat4("model", glm.scale(m_m, glm.vec3(0.95)))
                sphere_mesh.draw()

            for mn in monoliths:
                mn_m = glm.rotate(glm.translate(MAT4_IDENTITY, mn["pos"]), mn["spin"], glm.vec3(0.2, 1.0, 0.1))
                lit.vec3("uTint", mn["color"])
                lit.float("uEmissive", 0.42)
                lit.mat4("model", glm.scale(mn_m, glm.vec3(1.15, 2.55, 1.15)))
                cube_mesh.draw()

            if boss is not None:
                boss_base = glm.rotate(glm.translate(MAT4_IDENTITY, boss["pos"]), boss["spin"], AXIS_Y)
                lit.vec3("uTint", boss["color"])
                lit.float("uEmissive", 0.36)
                lit.mat4("model", glm.scale(boss_base, glm.vec3(4.8, 1.8, 3.8)))
                cube_mesh.draw()

                for w_x in (-3.9, 3.9):
                    lit.vec3("uTint", boss["ring_col"])
                    lit.float("uEmissive", 0.42)
                    lit.mat4("model", glm.scale(glm.translate(boss_base, glm.vec3(w_x, 0.0, 0.0)), glm.vec3(2.8, 0.55, 2.4)))
                    cube_mesh.draw()

                lit.vec3("uTint", glm.vec3(1.0, 0.92, 0.45))
                lit.float("uEmissive", 0.68)
                lit.mat4("model", glm.scale(glm.translate(boss_base, glm.vec3(0.0, 1.15, 0.0)), glm.vec3(1.45)))
                sphere_mesh.draw()

            if not boss_sector:
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, rock_diff)
                lit.float("uShininess", 32.0)
                for ast in asteroids:
                    box_base = glm.translate(MAT4_IDENTITY, ast.pos)
                    box_base = glm.rotate(box_base, ast.rot.x, AXIS_X)
                    box_base = glm.rotate(box_base, ast.rot.y, AXIS_Y)
                    box_base = glm.rotate(box_base, ast.rot.z, AXIS_Z)
                    lit.vec3("uTint", ast.color)
                    lit.float("uEmissive", 0.22)
                    lit.mat4("model", glm.scale(box_base, glm.vec3(ast.radius * 1.45)))
                    cube_mesh.draw()

                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, gate_diff)
                glActiveTexture(GL_TEXTURE1)
                glBindTexture(GL_TEXTURE_2D, gate_spec)
                lit.float("uShininess", 58.0)
                for g in gates:
                    m = glm.rotate(glm.translate(MAT4_IDENTITY, g.pos), -g.angle, AXIS_Y)
                    m = glm.scale(glm.rotate(m, math.pi * 0.5, AXIS_X), glm.vec3(2.35))
                    lit.mat4("model", m)
                    lit.vec3("uTint", g.color if g.cooldown <= 0.0 else glm.vec3(0.35, 0.45, 0.55))
                    lit.float("uEmissive", 0.40 if g.cooldown <= 0.0 else 0.06)
                    gate_mesh.draw()

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, hull_diff)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, hull_spec)
            lit.float("uShininess", 48.0)
            for drone in drones:
                d_base = glm.rotate(glm.translate(MAT4_IDENTITY, drone.pos), drone.spin, AXIS_Y)
                lit.vec3("uTint", drone.color)
                lit.float("uEmissive", 0.28)
                lit.mat4("model", glm.scale(d_base, glm.vec3(1.15, 0.34, 0.85)))
                cube_mesh.draw()

            for rdr in raiders:
                to_ship_r = ref_ship.pos - rdr["pos"]
                r_yaw = math.atan2(to_ship_r.x, to_ship_r.z)
                rdr_base = glm.rotate(glm.translate(MAT4_IDENTITY, rdr["pos"]), r_yaw, AXIS_Y)
                _draw_fighter_hull(
                    lit,
                    cube_mesh,
                    rdr_base,
                    0.56,
                    rdr["color"],
                    rdr["trim"],
                    glm.vec3(1.0, 0.22, 0.48),
                    emissive_base=0.36,
                )

            if state not in ("GAMEOVER", "MENU", "SHIP_SELECT", "DIFFICULTY"):
                if ship1.lives > 0:
                    hull1 = (
                        glm.vec3(1.0, 0.25, 0.25)
                        if (ship1.invuln > 0.0 and int(now * 18) % 2 == 0)
                        else (glm.vec3(0.75, 1.0, 0.88) if p1_od else active_spec["primary"])
                    )
                    m1 = glm.translate(MAT4_IDENTITY, ship1.pos)
                    m1 = glm.rotate(m1, ship1.yaw, AXIS_Y)
                    m1 = glm.rotate(m1, -ship1.pitch, AXIS_X)
                    m1 = glm.rotate(m1, ship1.roll, AXIS_Z)
                    _draw_fighter_hull(
                        lit,
                        cube_mesh,
                        m1,
                        1.0,
                        hull1,
                        glm.vec3(0.25, 1.0, 0.68) if p1_od else active_spec["trim"],
                        glm.vec3(1.0, 0.86, 0.25) if p1_od else active_spec["accent"],
                        emissive_base=0.34 if p1_od else 0.26,
                        spec_profile=active_spec,
                    )

                if multiplayer_mode and ship2.lives > 0:
                    hull2 = (
                        glm.vec3(1.0, 0.25, 0.25)
                        if (ship2.invuln > 0.0 and int(now * 18) % 2 == 0)
                        else (glm.vec3(1.0, 0.92, 0.55) if p2_od else p2_spec["primary"])
                    )
                    m2 = glm.translate(MAT4_IDENTITY, ship2.pos)
                    m2 = glm.rotate(m2, ship2.yaw, AXIS_Y)
                    m2 = glm.rotate(m2, -ship2.pitch, AXIS_X)
                    m2 = glm.rotate(m2, ship2.roll, AXIS_Z)
                    _draw_fighter_hull(
                        lit,
                        cube_mesh,
                        m2,
                        1.0,
                        hull2,
                        glm.vec3(1.0, 0.78, 0.20) if p2_od else p2_spec["trim"],
                        glm.vec3(0.28, 0.96, 1.00) if p2_od else p2_spec["accent"],
                        emissive_base=0.34 if p2_od else 0.26,
                        spec_profile=p2_spec,
                    )

        view_target = boss_blast_pos if boss_explosion_timer > 0.0 else (ref_ship.pos + fwd * 6.0)
        if multiplayer_mode and split_screen and state in ("PLAYING", "WARP_STREAM", "PAUSED") and boss_explosion_timer <= 0.0:
            glEnable(GL_SCISSOR_TEST)
            half_w = fb_w // 2
            c1_pos = ship1.pos - ship1.forward_dir() * 7.4 + glm.vec3(0.0, 2.5, 0.0)
            c2_pos = ship2.pos - ship2.forward_dir() * 7.4 + glm.vec3(0.0, 2.5, 0.0)
            render_world_pass(0, 0, half_w, fb_h, c1_pos, ship1.pos + ship1.forward_dir() * 6.0)
            render_world_pass(half_w, 0, fb_w - half_w, fb_h, c2_pos, ship2.pos + ship2.forward_dir() * 6.0)
            glDisable(GL_SCISSOR_TEST)
        else:
            glDisable(GL_SCISSOR_TEST)
            render_world_pass(0, 0, fb_w, fb_h, render_cam, view_target)

        glDisable(GL_SCISSOR_TEST)
        glViewport(0, 0, fb_w, fb_h)
        gs_pos = golden_star["pos"] if (golden_star is not None and golden_star["active"]) else None
        ship_label = f"2P ({active_spec['name']} + {p2_spec['name']})" if multiplayer_mode else active_spec["name"]
        hud.render(
            fb_w,
            fb_h,
            state,
            score,
            best_score,
            level,
            ship1.lives,
            ship1.max_lives,
            ship1.energy,
            ref_ship.pos,
            drones,
            money_items,
            ARENA_LIMIT,
            hit_flash,
            level_banner_timer,
            top_results=top_results,
            kill_progress=p1_kill_progress,
            beam_ready=p1_beam_ready,
            combo_mult=combo_mult,
            boss=boss,
            is_boss_level=boss_sector,
            menu_idx=menu_idx,
            settings_idx=settings_idx,
            sound_enabled=sound.enabled,
            planets=planets if not boss_sector else None,
            golden_star_pos=gs_pos,
            overdrive_active=overdrive_active,
            raiders=raiders,
            coins=coins,
            last_round_coins=last_round_coins,
            ship_catalog=SHIP_CATALOG,
            ship_idx=ship_idx,
            selected_ship_id=selected_ship_id,
            unlocked_ids=unlocked_ship_ids,
            ship_status_msg=ship_status_msg,
            active_ship_name=ship_label,
            fire_power=fire_power,
            speed_rating=speed_rating,
            proximity_warnings=proximity_warnings,
            time_now=float(now),
            difficulty=difficulty,
            difficulty_idx=difficulty_idx,
            p2_lives=ship2.lives if multiplayer_mode else 0,
            p2_max_lives=ship2.max_lives if multiplayer_mode else 0,
            p2_energy=ship2.energy if multiplayer_mode else 0.0,
            p2_kill_progress=p2_kill_progress if multiplayer_mode else 0,
            p2_beam_ready=p2_beam_ready if multiplayer_mode else False,
            p2_overdrive_active=p2_od,
            split_screen=multiplayer_mode and split_screen,
        )

        glfw.swap_buffers(window)

    sound.destroy()
    hud.destroy()
    cube_mesh.destroy()
    sphere_mesh.destroy()
    sky_mesh.destroy()
    creature_mesh.destroy()
    money_mesh.destroy()
    ring_mesh.destroy()
    gate_mesh.destroy()
    glDeleteTextures([hull_diff, hull_spec, rock_diff, gate_diff, gate_spec])
    glDeleteProgram(lit_prog)
    glDeleteProgram(unlit_prog)
    glfw.terminate()


if __name__ == "__main__":
    main()