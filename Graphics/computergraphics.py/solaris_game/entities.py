from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import glm


STAR_RADIUS = 4.2
ARENA_LIMIT = 46.0

PALETTE_STARS = [
    glm.vec3(1.00, 0.96, 0.82),
    glm.vec3(0.76, 0.92, 1.00),
    glm.vec3(1.00, 0.80, 0.92),
    glm.vec3(0.82, 1.00, 0.88),
]

PALETTE_BOXES = [
    glm.vec3(0.20, 0.95, 1.00),
    glm.vec3(1.00, 0.30, 0.78),
    glm.vec3(0.28, 1.00, 0.65),
    glm.vec3(1.00, 0.84, 0.22),
    glm.vec3(0.78, 0.42, 1.00),
    glm.vec3(1.00, 0.48, 0.22),
]

LEVEL_THEMES = [
    {
        "name": "SOLARIS CORE",
        "bg": glm.vec3(0.03, 0.02, 0.11),
        "star": glm.vec3(1.00, 0.78, 0.24),
        "accent": glm.vec3(0.22, 0.95, 1.00),
    },
    {
        "name": "NEON NEBULA",
        "bg": glm.vec3(0.05, 0.02, 0.14),
        "star": glm.vec3(1.00, 0.36, 0.78),
        "accent": glm.vec3(0.32, 1.00, 0.72),
    },
    {
        "name": "COBALT RIFT",
        "bg": glm.vec3(0.02, 0.05, 0.15),
        "star": glm.vec3(0.34, 0.86, 1.00),
        "accent": glm.vec3(1.00, 0.68, 0.24),
    },
    {
        "name": "EMERALD NOVA",
        "bg": glm.vec3(0.02, 0.08, 0.10),
        "star": glm.vec3(0.28, 1.00, 0.66),
        "accent": glm.vec3(0.95, 0.40, 1.00),
    },
]

HIGH_SCORES_PATH = Path(__file__).resolve().parent / "high_scores.json"


def get_level_theme(level: int) -> dict:
    return LEVEL_THEMES[(max(1, level) - 1) % len(LEVEL_THEMES)]


def load_top_results(limit: int = 5) -> list[dict]:
    if not HIGH_SCORES_PATH.exists():
        return []
    try:
        data = json.loads(HIGH_SCORES_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        cleaned = []
        for item in data:
            if isinstance(item, dict) and "score" in item:
                cleaned.append({
                    "score": int(item.get("score", 0)),
                    "level": int(item.get("level", 1)),
                })
        cleaned.sort(key=lambda x: x["score"], reverse=True)
        return cleaned[:limit]
    except Exception:
        return []


def save_run_result(score: int, level: int, limit: int = 5) -> list[dict]:
    results = load_top_results(limit=50)
    if score > 0:
        results.append({"score": int(score), "level": int(level)})
    results.sort(key=lambda x: x["score"], reverse=True)
    top = results[:limit]
    try:
        HIGH_SCORES_PATH.write_text(json.dumps(top, indent=2), encoding="utf-8")
    except Exception:
        pass
    return top


@dataclass
class PlayerShip:
    pos: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 1.5, 21.0))
    vel: glm.vec3 = field(default_factory=lambda: glm.vec3(-5.2, 0.0, 0.0))
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    lives: int = 5
    max_lives: int = 5
    energy: float = 100.0
    invuln: float = 0.0
    fire_cooldown: float = 0.0
    pulse_cooldown: float = 0.0

    def reset(self, spawn_pos: glm.vec3 | None = None, spawn_vel: glm.vec3 | None = None):
        self.pos = glm.vec3(spawn_pos) if spawn_pos is not None else glm.vec3(0.0, 1.5, 21.0)
        self.vel = glm.vec3(spawn_vel) if spawn_vel is not None else glm.vec3(-5.2, 0.0, 0.0)
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.lives = 5
        self.max_lives = 5
        self.energy = 100.0
        self.invuln = 1.2
        self.fire_cooldown = 0.0
        self.pulse_cooldown = 0.0

    def forward_dir(self) -> glm.vec3:
        cp = math.cos(self.pitch)
        return glm.normalize(glm.vec3(
            math.sin(self.yaw) * cp,
            math.sin(self.pitch),
            -math.cos(self.yaw) * cp,
        ))

    def right_dir(self) -> glm.vec3:
        fwd = self.forward_dir()
        up_ref = glm.vec3(0.0, 1.0, 0.0)
        r = glm.cross(fwd, up_ref)
        if glm.length(r) < 0.001:
            return glm.vec3(1.0, 0.0, 0.0)
        return glm.normalize(r)


@dataclass
class OrbitalPlanet:
    name: str
    orbit_radius: float
    angle: float
    speed: float
    radius: float
    y_offset: float
    color: glm.vec3
    ring_color: glm.vec3
    has_ring: bool = False
    spin: float = 0.0
    moon_angle: float = 0.0
    hp: int = 12
    alive: bool = True

    @property
    def pos(self) -> glm.vec3:
        return glm.vec3(
            math.cos(self.angle) * self.orbit_radius,
            self.y_offset + math.sin(self.angle * 1.5) * 1.1,
            math.sin(self.angle) * self.orbit_radius,
        )


@dataclass
class AsteroidBox:
    pos: glm.vec3
    vel: glm.vec3
    rot: glm.vec3
    rot_speed: glm.vec3
    radius: float
    hp: int
    color: glm.vec3


@dataclass
class PopCreature:
    pos: glm.vec3
    vel: glm.vec3
    color: glm.vec3
    phase: float = 0.0
    life: float = 9.0


@dataclass
class FlyingMoney:
    pos: glm.vec3
    vel: glm.vec3
    value: int = 150
    spin: float = 0.0
    bob_phase: float = 0.0
    life: float = 11.0


@dataclass
class EnemyDrone:
    pos: glm.vec3
    vel: glm.vec3
    hp: int = 3
    fire_timer: float = 1.1
    spin: float = 0.0
    color: glm.vec3 = field(default_factory=lambda: glm.vec3(1.0, 0.25, 0.45))


@dataclass
class WarpGate:
    orbit_radius: float
    angle: float
    y_offset: float
    color: glm.vec3
    angular_speed: float = 0.34
    spin: float = 0.0
    cooldown: float = 0.0
    hp: int = 4

    @property
    def pos(self) -> glm.vec3:
        return glm.vec3(
            math.cos(self.angle) * self.orbit_radius,
            self.y_offset,
            math.sin(self.angle) * self.orbit_radius,
        )


@dataclass
class LaserBolt:
    pos: glm.vec3
    vel: glm.vec3
    source: str = "player"
    life: float = 1.85


@dataclass
class Particle:
    pos: glm.vec3
    vel: glm.vec3
    color: glm.vec3
    size: float
    life: float
    max_life: float = field(init=False)

    def __post_init__(self):
        self.max_life = max(0.01, self.life)


@dataclass
class Shockwave:
    pos: glm.vec3
    color: glm.vec3
    max_radius: float = 10.0
    duration: float = 0.55
    age: float = 0.0


def apply_central_gravity(pos: glm.vec3, vel: glm.vec3, dt: float, strength_scale: float = 1.0):
    r_vec = -pos
    dist_sq = glm.dot(r_vec, r_vec)
    if dist_sq < 4.0:
        return
    dist = math.sqrt(dist_sq)
    grav_mag = (155.0 * strength_scale) / max(dist_sq, 36.0)
    vel += (r_vec / dist) * min(grav_mag, 22.0) * dt


def build_starfield(count: int = 320):
    stars = []
    for _ in range(count):
        u = random.uniform(-1.0, 1.0)
        theta = random.uniform(0.0, math.tau)
        s = math.sqrt(max(0.0, 1.0 - u * u))
        radius = random.uniform(75.0, 132.0)
        pos = glm.vec3(radius * s * math.cos(theta), radius * u, radius * s * math.sin(theta))
        scale = random.uniform(0.24, 0.68)
        tint = random.choice(PALETTE_STARS)
        stars.append((pos, scale, tint))
    return stars


def create_orbital_planets() -> list[OrbitalPlanet]:
    return [
        OrbitalPlanet("PYROS", 14.5, 0.4, 0.28, 1.35, 1.2, glm.vec3(1.00, 0.42, 0.24), glm.vec3(1.00, 0.80, 0.30), False),
        OrbitalPlanet("VERDANT", 22.0, 2.1, 0.20, 1.75, -1.5, glm.vec3(0.22, 0.95, 0.62), glm.vec3(0.55, 1.00, 0.82), True),
        OrbitalPlanet("AETHER", 30.5, 4.0, 0.15, 2.05, 2.0, glm.vec3(0.30, 0.78, 1.00), glm.vec3(0.95, 0.45, 0.90), True),
        OrbitalPlanet("VULCAN", 38.0, 5.3, 0.12, 1.60, -0.8, glm.vec3(0.92, 0.34, 0.78), glm.vec3(1.00, 0.88, 0.32), False),
    ]


def spawn_orbiting_asteroid(level: int) -> AsteroidBox:
    angle = random.uniform(0.0, math.tau)
    radius_orbit = random.uniform(12.5, ARENA_LIMIT - 4.0)
    y_pos = random.uniform(-6.5, 6.5)
    pos = glm.vec3(math.cos(angle) * radius_orbit, y_pos, math.sin(angle) * radius_orbit)

    tangent = glm.normalize(glm.vec3(-math.sin(angle), random.uniform(-0.22, 0.22), math.cos(angle)))
    speed = random.uniform(7.5, 13.0) + min(level * 0.75, 6.0)
    vel = tangent * speed

    rot = glm.vec3(random.uniform(0.0, math.tau), random.uniform(0.0, math.tau), random.uniform(0.0, math.tau))
    rot_speed = glm.vec3(random.uniform(-2.2, 2.2), random.uniform(-2.2, 2.2), random.uniform(-2.2, 2.2))
    box_radius = random.uniform(0.85, 1.55)
    hp = 2 + (level // 2)
    color = random.choice(PALETTE_BOXES)
    return AsteroidBox(pos=pos, vel=vel, rot=rot, rot_speed=rot_speed, radius=box_radius, hp=hp, color=color)


def spawn_pop_creature(origin: glm.vec3) -> PopCreature:
    ang = random.uniform(0.0, math.tau)
    spd = random.uniform(2.5, 6.5)
    vel = glm.vec3(math.cos(ang) * spd, random.uniform(1.5, 4.5), math.sin(ang) * spd)
    color = random.choice(PALETTE_BOXES)
    return PopCreature(pos=glm.vec3(origin), vel=vel, color=color, phase=random.uniform(0.0, math.tau), life=9.0)


def spawn_flying_money(origin: glm.vec3, value: int = 150) -> FlyingMoney:
    ang = random.uniform(0.0, math.tau)
    spd = random.uniform(3.0, 7.2)
    vel = glm.vec3(math.cos(ang) * spd, random.uniform(2.0, 5.0), math.sin(ang) * spd)
    return FlyingMoney(
        pos=glm.vec3(origin),
        vel=vel,
        value=value,
        spin=random.uniform(0.0, math.tau),
        bob_phase=random.uniform(0.0, math.tau),
        life=11.0,
    )


def spawn_enemy_drone(level: int) -> EnemyDrone:
    angle = random.uniform(0.0, math.tau)
    dist = random.uniform(22.0, ARENA_LIMIT - 2.0)
    y = random.uniform(-4.5, 5.0)
    pos = glm.vec3(math.cos(angle) * dist, y, math.sin(angle) * dist)
    tangent = glm.normalize(glm.vec3(-math.sin(angle), 0.0, math.cos(angle)))
    vel = tangent * (8.5 + min(level * 0.85, 6.5))
    hp = 2 + (level // 2)
    color = random.choice(PALETTE_BOXES)
    return EnemyDrone(
        pos=pos,
        vel=vel,
        hp=hp,
        fire_timer=random.uniform(0.65, 1.35),
        spin=0.0,
        color=color,
    )