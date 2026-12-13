import math
from PIL import Image, ImageDraw, ImageFont
import glm
from OpenGL.GL import *
import numpy as np


_OVERLAY_VS = """#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aUV;

out vec2 vUV;

void main()
{
    vUV = aUV;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

_OVERLAY_FS = """#version 330 core
in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uTex;
uniform float uAlpha;

void main()
{
    vec4 texCol = texture(uTex, vUV);
    FragColor = vec4(texCol.rgb, texCol.a * uAlpha);
}
"""


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


class HudRenderer:
    def __init__(self):
        self.prog = self._build_program()
        self.vao, self.vbo = self._build_quad()
        self.tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

        self._last_size = (0, 0)
        self._font_title = None
        self._font_sub = None
        self._font_hud = None
        self._font_small = None

    def _ensure_fonts(self, fb_h: int):
        scale = max(0.75, fb_h / 800.0)
        key = (int(scale * 100), fb_h)
        if key == self._last_size:
            return
        self._last_size = key
        self._font_title = _load_font(max(24, int(round(44 * scale))))
        self._font_sub = _load_font(max(16, int(round(22 * scale))))
        self._font_hud = _load_font(max(14, int(round(18 * scale))))
        self._font_small = _load_font(max(12, int(round(14 * scale))))

    def _build_program(self) -> int:
        vs = glCreateShader(GL_VERTEX_SHADER)
        glShaderSource(vs, _OVERLAY_VS)
        glCompileShader(vs)
        if not glGetShaderiv(vs, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(vs).decode("utf-8", errors="replace"))

        fs = glCreateShader(GL_FRAGMENT_SHADER)
        glShaderSource(fs, _OVERLAY_FS)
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

    def _build_quad(self):
        verts = np.array([
            -1.0,  1.0,  0.0, 0.0,
            -1.0, -1.0,  0.0, 1.0,
             1.0, -1.0,  1.0, 1.0,
            -1.0,  1.0,  0.0, 0.0,
             1.0, -1.0,  1.0, 1.0,
             1.0,  1.0,  1.0, 0.0,
        ], dtype=np.float32)

        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)
        return vao, vbo

    def _draw_centered(self, draw: ImageDraw.ImageDraw, y: int, text: str, font, fill, width: int):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        x = (width - tw) // 2
        draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0, 210))
        draw.text((x, y), text, font=font, fill=fill)
        return bbox[3] - bbox[1]

    def _draw_bar(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, ratio: float, fg_rgba, bg_rgba=(20, 28, 48, 210)):
        ratio = max(0.0, min(1.0, ratio))
        draw.rectangle([x, y, x + w, y + h], fill=bg_rgba, outline=(140, 220, 255, 210), width=2)
        inner_w = int((w - 4) * ratio)
        if inner_w > 0:
            draw.rectangle([x + 2, y + 2, x + 2 + inner_w, y + h - 2], fill=fg_rgba)

    def render(
        self,
        fb_w: int,
        fb_h: int,
        state: str,
        score: int,
        best_score: int,
        level: int,
        lives: int,
        max_lives: int,
        energy: float,
        ship_pos: glm.vec3,
        drones,
        money_items,
        arena_limit: float,
        hit_flash: float,
        level_banner_timer: float,
        top_results=None,
        kill_progress: int = 0,
        beam_ready: bool = False,
        combo_mult: int = 1,
        boss=None,
        is_boss_level: bool = False,
        menu_idx: int = 0,
        settings_idx: int = 0,
        sound_enabled: bool = True,
        planets=None,
        golden_star_pos=None,
        overdrive_active: bool = False,
        raiders=None,
        coins: int = 0,
        last_round_coins: int = 0,
        ship_catalog=None,
        ship_idx: int = 0,
        selected_ship_id: str = "vanguard",
        unlocked_ids=None,
        ship_status_msg: str = "",
        active_ship_name: str = "VANGUARD MK-I",
        fire_power: int = 4,
        speed_rating: int = 5,
        proximity_warnings=None,
        time_now: float = 0.0,
        difficulty: str = "HARD",
        difficulty_idx: int = 2,
        p2_lives: int = 0,
        p2_max_lives: int = 0,
        p2_energy: float = 0.0,
        p2_kill_progress: int = 0,
        p2_beam_ready: bool = False,
        p2_overdrive_active: bool = False,
        split_screen: bool = False,
        multiplayer_mode: bool = False,
    ):
        if fb_w <= 0 or fb_h <= 0:
            return
        self._ensure_fonts(fb_h)

        is_2p = bool(multiplayer_mode or p2_max_lives > 0)
        img = Image.new("RGBA", (fb_w, fb_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        if hit_flash > 0.01:
            alpha = int(min(130, hit_flash * 125))
            draw.rectangle([0, 0, fb_w, fb_h], fill=(255, 45, 85, alpha))

        if state == "MENU":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 165))
            self._draw_centered(draw, int(fb_h * 0.10), "SOLARIS", self._font_title, (80, 245, 255, 255), fb_w)
            mp_status = "ON (2P SPLIT)" if is_2p else "OFF (1P REGULAR)"
            self._draw_centered(
                draw,
                int(fb_h * 0.17),
                f"MULTIPLAYER: {mp_status}  |  difficulty: {difficulty}  |  COINS: {coins}",
                self._font_sub,
                (255, 220, 90, 255),
                fb_w,
            )

            items = [
                "START MISSION",
                f"MULTIPLAYER MODE: {'ON' if is_2p else 'OFF'}",
                f"difficulty: {difficulty}",
                f"mode: {active_ship_name}",
                "HOW TO PLAY",
                "HIGH SCORES",
                "SETTINGS",
            ]
            start_y = int(fb_h * 0.25)
            gap = int(fb_h * 0.078)
            for i, label in enumerate(items):
                selected = (i == menu_idx)
                col = (255, 90, 195, 255) if selected else (215, 235, 255, 235)
                prefix = "> " if selected else "  "
                self._draw_centered(draw, start_y + i * gap, f"{prefix}{label}", self._font_sub, col, fb_w)

            self._draw_centered(
                draw,
                int(fb_h * 0.88),
                "W/S or UP/DOWN to select  |  ENTER / SPACE to confirm",
                self._font_small,
                (150, 205, 240, 220),
                fb_w,
            )

        elif state == "DIFFICULTY":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 185))
            self._draw_centered(draw, int(fb_h * 0.12), "SELECT difficulty", self._font_title, (255, 215, 80, 255), fb_w)
            self._draw_centered(draw, int(fb_h * 0.20), f"CURRENT difficulty: {difficulty}", self._font_sub, (80, 245, 255, 255), fb_w)

            modes = ["EASY", "MEDIUM", "HARD"]
            start_y = int(fb_h * 0.34)
            gap = int(fb_h * 0.11)
            for i, m_name in enumerate(modes):
                sel = (i == difficulty_idx)
                active_tag = " [ACTIVE]" if m_name == difficulty else ""
                col = (255, 95, 195, 255) if sel else (215, 235, 255, 235)
                prefix = "> " if sel else "  "
                self._draw_centered(draw, start_y + i * gap, f"{prefix}{m_name}{active_tag}", self._font_sub, col, fb_w)

            self._draw_centered(draw, int(fb_h * 0.84), "ENTER / SPACE to equip  |  ESC / M for menu", self._font_small, (150, 205, 240, 220), fb_w)

        elif state == "SHIP_SELECT":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 185))
            self._draw_centered(draw, int(fb_h * 0.09), "HANGAR // mode: SELECTION", self._font_title, (80, 245, 255, 255), fb_w)
            self._draw_centered(draw, int(fb_h * 0.16), f"COINS: {coins}   |   EQUIPPED mode: {active_ship_name}", self._font_sub, (255, 220, 85, 255), fb_w)

            catalog = ship_catalog or []
            start_y = int(fb_h * 0.25)
            gap = int(fb_h * 0.085)
            for i, s in enumerate(catalog):
                sel = (i == ship_idx)
                unlocked = (unlocked_ids is not None and s["id"] in unlocked_ids) or not s.get("exclusive", False)
                equipped = (s["id"] == selected_ship_id)
                status = "EQUIPPED" if equipped else ("UNLOCKED" if unlocked else f"COST: {s['cost']}")
                line = f"{s['name']}  [PWR {s['fire_power']} | SPD {s['speed_rating']}] - {status}"
                col = (255, 95, 195, 255) if sel else (215, 235, 255, 235)
                prefix = "> " if sel else "  "
                self._draw_centered(draw, start_y + i * gap, f"{prefix}{line}", self._font_hud, col, fb_w)

            if ship_status_msg:
                self._draw_centered(draw, int(fb_h * 0.74), ship_status_msg, self._font_sub, (95, 255, 175, 255), fb_w)
            self._draw_centered(draw, int(fb_h * 0.85), "ENTER / SPACE to equip or unlock  |  ESC / M for menu", self._font_small, (150, 205, 240, 220), fb_w)

        elif state == "HOW_TO_PLAY":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 185))
            self._draw_centered(draw, int(fb_h * 0.09), "HOW TO PLAY", self._font_title, (80, 245, 255, 255), fb_w)
            lines = [
                "PLAYER 1: W/S Pitch | A/D Yaw | E/Q Thrust/Brake | LSHIFT Boost | SPACE Fire | F/B/X",
                "MULTIPLAYER (P2 RIGHT HALF): UP/DOWN Pitch | LEFT/RIGHT Yaw | KP+/- Thrust/Brake | RSHIFT Boost | ENTER/KP_0 Fire",
                "P2 Specials: J Shockwave Pulse (55 Energy) | K Mega Beam | L Overdrive (70 Energy)",
                "Enable MULTIPLAYER MODE in Menu before starting  |  P: Pause  |  M / ESC: Main Menu",
            ]
            y = int(fb_h * 0.25)
            for line in lines:
                self._draw_centered(draw, y, line, self._font_hud, (220, 240, 255, 245), fb_w)
                y += int(fb_h * 0.105)
            self._draw_centered(draw, int(fb_h * 0.85), "Press ENTER, SPACE, ESC, or M to return", self._font_small, (150, 205, 240, 220), fb_w)

        elif state == "HIGH_SCORES":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 185))
            self._draw_centered(draw, int(fb_h * 0.11), "HIGH SCORES", self._font_title, (255, 220, 85, 255), fb_w)
            rows = top_results or []
            y = int(fb_h * 0.26)
            if not rows:
                self._draw_centered(draw, y, "NO RECORDED RUNS YET", self._font_sub, (200, 220, 240, 230), fb_w)
            else:
                for idx, item in enumerate(rows[:5], start=1):
                    self._draw_centered(draw, y, f"#{idx}   SCORE: {item.get('score', 0)}   |   LEVEL {item.get('level', 1)}", self._font_sub, (225, 245, 255, 245), fb_w)
                    y += int(fb_h * 0.09)
            self._draw_centered(draw, int(fb_h * 0.85), "Press ENTER, SPACE, ESC, or M to return", self._font_small, (150, 205, 240, 220), fb_w)

        elif state == "SETTINGS":
            draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 185))
            self._draw_centered(draw, int(fb_h * 0.13), "SETTINGS", self._font_title, (80, 245, 255, 255), fb_w)
            opts = [
                f"SOUND FX: {'ON' if sound_enabled else 'OFF'}",
                "BACK TO MAIN MENU",
            ]
            y = int(fb_h * 0.34)
            for i, text in enumerate(opts):
                sel = (i == settings_idx)
                col = (255, 95, 195, 255) if sel else (215, 235, 255, 235)
                prefix = "> " if sel else "  "
                self._draw_centered(draw, y + i * int(fb_h * 0.11), f"{prefix}{text}", self._font_sub, col, fb_w)
            self._draw_centered(draw, int(fb_h * 0.85), "ENTER to toggle/select  |  ESC / M to return", self._font_small, (150, 205, 240, 220), fb_w)

        elif state in ("PLAYING", "WARP_STREAM", "PAUSED", "GAMEOVER"):
            mid_x = fb_w // 2
            if is_2p and split_screen and state in ("PLAYING", "WARP_STREAM", "PAUSED"):
                draw.rectangle([mid_x - 5, 0, mid_x + 5, fb_h], fill=(80, 245, 255, 55))
                draw.rectangle([mid_x - 2, 0, mid_x + 2, fb_h], fill=(220, 250, 255, 235))
                draw.text((mid_x - 84, fb_h - 26), "P1 [WASD]", font=self._font_small, fill=(80, 245, 255, 245))
                draw.text((mid_x + 12, fb_h - 26), "P2 [ARROWS]", font=self._font_small, fill=(255, 220, 85, 245))

            pad = max(14, int(fb_w * 0.018))
            draw.text((pad, pad), f"SCORE: {score}   BEST: {best_score}   x{combo_mult}", font=self._font_hud, fill=(255, 255, 255, 255))
            sector_tag = "BOSS SECTOR" if is_boss_level else f"LEVEL {level}"
            draw.text(
                (pad, pad + int(fb_h * 0.036)),
                f"{sector_tag}  |  difficulty: {difficulty}  |  mode: {active_ship_name}  |  COINS: {coins}",
                font=self._font_small,
                fill=(120, 240, 255, 245),
            )

            bar_w = max(140, int(fb_w * 0.135))
            bar_h = max(13, int(fb_h * 0.019))
            hp_y = pad + int(fb_h * 0.072)
            en_y = hp_y + bar_h + 7

            # Player 1 HUD
            p1_label = "P1" if is_2p else "SHIP"
            draw.text((pad, hp_y - 18), p1_label, font=self._font_small, fill=(80, 245, 255, 255))
            self._draw_bar(draw, pad, hp_y, bar_w, bar_h, lives / max(1, max_lives), (255, 70, 125, 245))
            draw.text((pad + bar_w + 8, hp_y - 2), f"HULL {lives}/{max_lives}", font=self._font_small, fill=(255, 190, 210, 255))

            self._draw_bar(draw, pad, en_y, bar_w, bar_h, energy / 100.0, (45, 225, 255, 245))
            draw.text((pad + bar_w + 8, en_y - 2), f"ENERGY {int(energy)}%", font=self._font_small, fill=(180, 245, 255, 255))

            p1_beam_txt = "BEAM READY [B]" if beam_ready else f"BEAM {kill_progress}/8"
            p1_beam_col = (255, 230, 80, 255) if beam_ready else (190, 215, 240, 235)
            draw.text((pad, en_y + bar_h + 6), p1_beam_txt, font=self._font_small, fill=p1_beam_col)
            if overdrive_active:
                draw.text((pad, en_y + bar_h + 24), "OVERDRIVE ACTIVE", font=self._font_small, fill=(95, 255, 175, 255))

            # Player 2 HUD (only when multiplayer mode is active)
            if is_2p:
                p2_x = mid_x + pad
                draw.text((p2_x, hp_y - 18), "P2", font=self._font_small, fill=(255, 220, 85, 255))
                self._draw_bar(draw, p2_x, hp_y, bar_w, bar_h, p2_lives / max(1, p2_max_lives), (255, 130, 70, 245))
                draw.text((p2_x + bar_w + 8, hp_y - 2), f"HULL {p2_lives}/{p2_max_lives}", font=self._font_small, fill=(255, 205, 185, 255))

                self._draw_bar(draw, p2_x, en_y, bar_w, bar_h, p2_energy / 100.0, (255, 210, 65, 245))
                draw.text((p2_x + bar_w + 8, en_y - 2), f"ENERGY {int(p2_energy)}%", font=self._font_small, fill=(255, 235, 165, 255))

                p2_beam_txt = "P2 BEAM READY [K]" if p2_beam_ready else f"P2 BEAM {p2_kill_progress}/8"
                p2_beam_col = (255, 230, 80, 255) if p2_beam_ready else (190, 215, 240, 235)
                draw.text((p2_x, en_y + bar_h + 6), p2_beam_txt, font=self._font_small, fill=p2_beam_col)
                if p2_overdrive_active:
                    draw.text((p2_x, en_y + bar_h + 24), "P2 OVERDRIVE ACTIVE", font=self._font_small, fill=(95, 255, 175, 255))

            if boss is not None and state == "PLAYING":
                bw = max(240, int(fb_w * 0.28))
                bh = max(15, int(fb_h * 0.021))
                bx = (fb_w - bw) // 2
                by = pad
                ratio = max(0.0, boss.get("hp", 0) / max(1, boss.get("max_hp", 1)))
                self._draw_bar(draw, bx, by, bw, bh, ratio, (255, 65, 130, 250))
                self._draw_centered(draw, by + bh + 4, f"DREADNOUGHT BOSS  {max(0, boss.get('hp', 0))}/{boss.get('max_hp', 1)}", self._font_small, (255, 175, 205, 255), fb_w)

            if is_boss_level and boss is None and state == "PLAYING":
                pulse = 0.75 + 0.25 * math.sin(time_now * 10.0)
                self._draw_centered(
                    draw,
                    int(fb_h * 0.16),
                    "BOSS DESTROYED // SUPER-DETONATION IN PROGRESS",
                    self._font_sub,
                    (255, 225, 85, int(255 * pulse)),
                    fb_w,
                )

            if level_banner_timer > 0.0 and state == "PLAYING":
                banner_txt = f"BOSS SECTOR {level}" if is_boss_level else f"SECTOR {level}"
                self._draw_centered(draw, int(fb_h * 0.24), banner_txt, self._font_title, (255, 235, 95, 255), fb_w)

            if state == "WARP_STREAM":
                self._draw_centered(draw, int(fb_h * 0.44), "WARP STREAM ENGAGED", self._font_title, (80, 245, 255, 255), fb_w)
                self._draw_centered(draw, int(fb_h * 0.52), f"ENTERING SECTOR {level + 1}...", self._font_sub, (255, 120, 210, 255), fb_w)

            if proximity_warnings:
                cx, cy = fb_w // 2, fb_h // 2
                for w_item in proximity_warnings[:6]:
                    sx = float(w_item.get("sx", 0.0))
                    sy = float(w_item.get("sy", 0.0))
                    ang = math.atan2(sy, sx)
                    rad = min(fb_w, fb_h) * 0.22
                    wx = int(cx + math.cos(ang) * rad)
                    wy = int(cy + math.sin(ang) * rad)
                    urg = float(w_item.get("urgency", 0.5))
                    r_dot = max(4, int(5 + urg * 5))
                    draw.ellipse([wx - r_dot, wy - r_dot, wx + r_dot, wy + r_dot], fill=(255, 70, 95, 215))

            if state == "PAUSED":
                draw.rectangle([0, 0, fb_w, fb_h], fill=(8, 10, 28, 165))
                self._draw_centered(draw, int(fb_h * 0.36), "PAUSED", self._font_title, (80, 245, 255, 255), fb_w)
                self._draw_centered(draw, int(fb_h * 0.46), "Press P to resume  |  M or ESC for main menu", self._font_sub, (220, 240, 255, 240), fb_w)

            elif state == "GAMEOVER":
                draw.rectangle([0, 0, fb_w, fb_h], fill=(16, 6, 22, 195))
                self._draw_centered(draw, int(fb_h * 0.24), "GAME OVER", self._font_title, (255, 75, 125, 255), fb_w)
                self._draw_centered(draw, int(fb_h * 0.34), f"FINAL SCORE: {score}   |   BEST: {best_score}", self._font_sub, (255, 235, 110, 255), fb_w)
                self._draw_centered(draw, int(fb_h * 0.41), f"difficulty: {difficulty}   |   mode: {active_ship_name}   |   COINS EARNED: +{last_round_coins}", self._font_hud, (120, 245, 255, 255), fb_w)
                self._draw_centered(draw, int(fb_h * 0.55), "Press R to restart  |  M or ESC for main menu", self._font_sub, (225, 240, 255, 240), fb_w)

        arr = np.asarray(img, dtype=np.uint8)
        glUseProgram(self.prog)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        loc_alpha = glGetUniformLocation(self.prog, "uAlpha")
        if loc_alpha != -1:
            glUniform1f(loc_alpha, 1.0)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, fb_w, fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, arr.tobytes())

        loc_tex = glGetUniformLocation(self.prog, "uTex")
        if loc_tex != -1:
            glUniform1i(loc_tex, 0)

        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glEnable(GL_DEPTH_TEST)

    def destroy(self):
        if self.tex:
            glDeleteTextures([self.tex])
            self.tex = 0
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0
        if self.prog:
            glDeleteProgram(self.prog)
            self.prog = 0