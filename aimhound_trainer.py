"""
AIMHOUND // True 3D First-Person Hound Arena (aimhound_trainer.py)
------------------------------------------------------------------
Vanguard-safe 144 FPS 3D shooting range powered by vectorized NumPy
perspective projection (`FOV = 103°`, Valorant `0.07°/count` yaw & pitch math),
pre-rendered alpha glow sprites, procedural audio feedback, 6 auto-generated
procedural drills (`[G]` regenerate), and `./reports/arena_history.json` logging.

Supports:
  - Embedded 144Hz surface mode inside `aimhound_hub.py` (`HoundArenaEngine`)
  - Standalone first-person Pygame window mode (`AimhoundTrainerApp`)
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Guard stdout/stderr BEFORE any import for --windowed PyInstaller builds
if sys.stdout is None:
    try:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    except OSError:
        sys.stdout = io.StringIO()
if sys.stderr is None:
    try:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    except OSError:
        sys.stderr = io.StringIO()

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

# =====================================================================
# 1. BRAND TOKENS, VALORANT MATH & 6 PROCEDURAL DRILL MODES
# =====================================================================
WIDTH, HEIGHT = 1280, 720
FPS = 144
VALORANT_YAW_MULT = 0.07
VALORANT_HFOV_DEG = 103.0
EYE_HEIGHT_M = 1.65

BG_OBSIDIAN = (9, 10, 15)
BG_GUNMETAL = (16, 20, 30)
BORDER_DARK = (40, 48, 68)
GLASS_EDGE = (72, 86, 118)
HOUND_CRIMSON = (255, 30, 39)
HOUND_CRIMSON_DARK = (112, 18, 26)
RADIANT_CYAN = (0, 245, 212)
RADIANT_CYAN_DIM = (12, 92, 84)
SPIKE_AMBER = (255, 184, 0)
TEXT_WHITE = (244, 246, 248)
TEXT_MUTED = (148, 163, 184)

MODE_FLICK_LAB = "ADAPTIVE FLICK LAB"
MODE_HEAD_CORRIDOR = "3D HEAD-HEIGHT CORRIDOR"
MODE_ANTIFLASH_3D = "ANTI-FLASH 3D TURN"
MODE_MICRO_CLUSTER = "MICRO-CLUSTER BURST"
MODE_REACTIVE_TRACK = "REACTIVE TRACKING WAVE"
MODE_SURVIVAL_RAMP = "ENDLESS SURVIVAL RAMP"

MODES: List[str] = [
    MODE_FLICK_LAB,
    MODE_HEAD_CORRIDOR,
    MODE_ANTIFLASH_3D,
    MODE_MICRO_CLUSTER,
    MODE_REACTIVE_TRACK,
    MODE_SURVIVAL_RAMP,
]


def _get_reports_dir() -> Path:
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    rep = base / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    return rep


def load_weak_side_from_telemetry() -> str:
    """Reads `dominant_weak_side` from `./reports/latest_telemetry.json` if present."""
    p = _get_reports_dir() / "latest_telemetry.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            side = str(data.get("dominant_weak_side", "left")).strip().lower()
            if side in ("left", "right"):
                return side
        except Exception:
            pass
    return "left"


def save_arena_summary(summary: Dict[str, Any]) -> None:
    """Appends completed drill telemetry to `./reports/arena_history.json` (max 50 entries)."""
    p = _get_reports_dir() / "arena_history.json"
    history: List[Dict[str, Any]] = []
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []
    history.append(summary)
    history = history[-50:]
    try:
        p.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except OSError:
        pass


# =====================================================================
# 2. DATA STRUCTURES
# =====================================================================
@dataclass
class Target3D:
    x: float
    y: float
    z: float
    head_r: float
    spawn_time: float
    start_yaw: float
    vx: float = 0.0
    vz: float = 0.0
    x_min: float = -8.5
    x_max: float = 8.5
    switch_timer: float = 0.5
    hp: float = 1.0
    overshot: bool = False
    is_tracking: bool = False


@dataclass
class Pillar3D:
    x: float
    z: float
    half_w: float = 0.65
    height: float = 2.65


@dataclass
class FlashOrb3D:
    x: float
    y: float
    z: float
    spawn_time: float
    origin_yaw_deg: float
    dodged: bool = False
    detonated: bool = False
    fuse_sec: float = 0.32


@dataclass
class Particle3D:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    color: Tuple[int, int, int]
    life: float
    max_life: float


@dataclass
class FloatingPopup:
    surf: pygame.Surface
    sx: float
    sy: float
    life: float
    max_life: float = 0.65


# =====================================================================
# 3. SAFE FONTS, PRE-RENDERED SPRITES & PROCEDURAL SOUND SYNTH
# =====================================================================
def load_safe_font(size: int, bold: bool = False) -> pygame.font.Font:
    if not pygame.font.get_init():
        pygame.font.init()
    for family in ("consolas", "couriernew", None):
        try:
            font = pygame.font.SysFont(family, size, bold=bold)
            if font is not None:
                return font
        except Exception:
            continue
    return pygame.font.Font(None, size)


def init_pygame_headless() -> None:
    if not pygame.font.get_init():
        pygame.font.init()


def _make_radial_glow_sprite(radius: int, color: Tuple[int, int, int], max_alpha: int = 120) -> pygame.Surface:
    """Pre-renders a smooth alpha radial glow sprite once at init (zero per-frame blur!)."""
    size = radius * 2
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / float(radius)
    alpha = np.clip(np.maximum(0.0, 1.0 - dist) ** 2.2 * max_alpha, 0, 255).astype(np.uint8)
    arr_rgb = pygame.surfarray.pixels3d(surf)
    arr_a = pygame.surfarray.pixels_alpha(surf)
    arr_rgb[:, :, 0] = color[0]
    arr_rgb[:, :, 1] = color[1]
    arr_rgb[:, :, 2] = color[2]
    arr_a[:, :] = alpha.T
    del arr_rgb, arr_a
    return surf


GLOW_MIP_SIZES: Tuple[int, ...] = (20, 28, 38, 52, 70, 94, 124, 160)


def _build_glow_mip_bank(color: Tuple[int, int, int], max_alpha: int = 120) -> Dict[int, pygame.Surface]:
    """Pre-renders a discrete mipmap bank of radial glow sprites once at init (zero per-frame scaling)."""
    base = _make_radial_glow_sprite(80, color, max_alpha=max_alpha)
    return {sz: pygame.transform.smoothscale(base, (sz, sz)) for sz in GLOW_MIP_SIZES}


def _pick_glow_sprite(bank: Dict[int, pygame.Surface], target_size: int) -> pygame.Surface:
    for sz in GLOW_MIP_SIZES:
        if sz >= target_size:
            return bank[sz]
    return bank[GLOW_MIP_SIZES[-1]]


def _build_procedural_sounds() -> Dict[str, Any]:
    """Synthesizes crisp WebAudio-style hit/headshot/flash cues via NumPy once at init."""
    sounds: Dict[str, Any] = {}
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        sr = 44100

        def _make_tone(freqs: List[float], dur: float, vol: float = 0.28, decay: float = 28.0) -> pygame.mixer.Sound:
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            wave = np.zeros_like(t)
            for f in freqs:
                wave += np.sin(2.0 * np.pi * f * t)
            wave /= max(1, len(freqs))
            env = np.exp(-decay * t)
            pcm = np.clip(wave * env * vol * 32767.0, -32767, 32767).astype(np.int16)
            stereo = np.column_stack((pcm, pcm))
            return pygame.sndarray.make_sound(stereo)

        sounds["headshot"] = _make_tone([1320.0, 2640.0, 3520.0], 0.11, vol=0.30, decay=34.0)
        sounds["body"] = _make_tone([420.0, 680.0], 0.08, vol=0.22, decay=38.0)
        sounds["shot"] = _make_tone([190.0, 310.0], 0.05, vol=0.14, decay=55.0)
        sounds["flash_warn"] = _make_tone([980.0, 1480.0], 0.14, vol=0.24, decay=18.0)
        sounds["dodge_ok"] = _make_tone([740.0, 1110.0], 0.12, vol=0.22, decay=24.0)
    except Exception:
        pass
    return sounds


# =====================================================================
# 4. VECTORIZED 3D ROOM GEOMETRY BUILDER
# =====================================================================
def _build_3d_room_segments() -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """
    Pre-builds all 3D shooting range line segments `(N, 3)` start & end points
    once so every frame projects the entire 3D arena in ONE NumPy matrix multiply.
    """
    starts: List[Tuple[float, float, float]] = []
    ends: List[Tuple[float, float, float]] = []
    colors: List[Tuple[int, int, int]] = []

    half_w = 13.0
    max_z = 34.0
    ceil_y = 6.8

    def add_seg(p0: Tuple[float, float, float], p1: Tuple[float, float, float], col: Tuple[int, int, int]) -> None:
        starts.append(p0)
        ends.append(p1)
        colors.append(col)

    # Floor receding depth lines (X = -12 .. +12 step 2m)
    for gx in range(-12, 13, 2):
        col = (24, 52, 54) if gx == 0 else (20, 26, 40)
        add_seg((float(gx), 0.0, 2.0), (float(gx), 0.0, max_z), col)

    # Floor horizontal depth lines (Z = 4 .. 34 step 2m), highlighted at 10m / 20m / 30m
    for gz in range(4, 35, 2):
        if gz in (10, 20, 30):
            col = (0, 128, 116)
        else:
            col = (20, 26, 40)
        add_seg((-half_w, 0.0, float(gz)), (half_w, 0.0, float(gz)), col)

    # Side walls vertical ribs & ceiling rails
    for side in (-half_w, half_w):
        add_seg((side, 0.0, 2.0), (side, 0.0, max_z), (42, 52, 74))
        add_seg((side, ceil_y, 2.0), (side, ceil_y, max_z), (30, 38, 56))
        # Glowing eye-height (1.65m) crimson trim rail along side walls
        add_seg((side, EYE_HEIGHT_M, 2.0), (side, EYE_HEIGHT_M, max_z), (115, 22, 30))
        for gz in range(6, 35, 4):
            add_seg((side, 0.0, float(gz)), (side, ceil_y, float(gz)), (24, 30, 46))

    # Back wall frame & glowing head-level horizon line (Δy = 0 at y = 1.65m)
    add_seg((-half_w, 0.0, max_z), (half_w, 0.0, max_z), (60, 74, 102))
    add_seg((-half_w, ceil_y, max_z), (half_w, ceil_y, max_z), (42, 52, 74))
    add_seg((-half_w, EYE_HEIGHT_M, max_z), (half_w, EYE_HEIGHT_M, max_z), (0, 165, 148))

    # Overhead tactical ceiling ribs
    for gz in (10.0, 20.0, 30.0):
        add_seg((-half_w, ceil_y, gz), (half_w, ceil_y, gz), (24, 30, 46))

    return (
        np.asarray(starts, dtype=np.float32),
        np.asarray(ends, dtype=np.float32),
        colors,
    )


# =====================================================================
# 5. CORE 144 FPS 3D HOUND ARENA ENGINE
# =====================================================================
class HoundArenaEngine:
    """
    True 3D First-Person Shooting Range rendered onto a `pygame.Surface`.
    Vectorized NumPy 3D projection, pre-rendered alpha sprites, cached HUD labels,
    6 auto-generated procedural drills, and `./reports/arena_history.json` logging.
    """

    def __init__(self, width: int = WIDTH, height: int = HEIGHT, initial_mode_idx: int = 0) -> None:
        init_pygame_headless()
        self.width = max(640, int(width))
        self.height = max(420, int(height))
        self.surface = pygame.Surface((self.width, self.height))
        self._update_focal()

        # Cached Fonts
        self.font_title = load_safe_font(22, bold=True)
        self.font_hud = load_safe_font(14, bold=True)
        self.font_small = load_safe_font(12, bold=False)
        self.font_marker = load_safe_font(12, bold=True)

        # Pre-rendered Static Text Surfaces (never re-rendered inside 144Hz loop!)
        self._surf_title = self.font_title.render("AIMHOUND // 3D ARENA", True, TEXT_WHITE)
        self._surf_idle_prompt = self.font_title.render(
            "CLICK OR PRESS [SPACE] TO LOCK IN  |  [G] NEW DRILL SEED", True, TEXT_WHITE
        )
        self._dist_marker_surfs = {
            10: self.font_marker.render("10m", True, RADIANT_CYAN),
            20: self.font_marker.render("20m", True, RADIANT_CYAN),
            30: self.font_marker.render("30m", True, RADIANT_CYAN),
        }
        self._hud_cache: Dict[str, Tuple[str, pygame.Surface]] = {}

        # Pre-rendered Alpha Glow Sprite Mipmap Banks (ZERO per-frame pygame.transform.scale!)
        self._glow_crimson_bank = _build_glow_mip_bank(HOUND_CRIMSON, max_alpha=115)
        self._glow_cyan_bank = _build_glow_mip_bank(RADIANT_CYAN, max_alpha=125)
        self._glow_amber_bank = _build_glow_mip_bank(SPIKE_AMBER, max_alpha=150)

        # Pre-allocated Anti-Flash Blind Surface (ZERO per-frame pygame.Surface allocation!)
        self._blind_surf = pygame.Surface((self.width, self.height))
        self._blind_surf.fill((255, 245, 210))

        # Procedural Hit Audio
        self._sounds = _build_procedural_sounds()

        # Pre-built 3D Room Segment Arrays with EYE_HEIGHT_M already subtracted (ZERO per-frame copies!)
        p0, p1, self._room_cols = _build_3d_room_segments()
        p0[:, 1] -= EYE_HEIGHT_M
        p1[:, 1] -= EYE_HEIGHT_M
        self._room_p0_rel = np.ascontiguousarray(p0, dtype=np.float32)
        self._room_p1_rel = np.ascontiguousarray(p1, dtype=np.float32)
        self._cam_buf0 = np.empty_like(self._room_p0_rel)
        self._cam_buf1 = np.empty_like(self._room_p1_rel)
        dist_pts = np.asarray(
            [[-11.8, 0.25 - EYE_HEIGHT_M, 10.0], [-11.8, 0.25 - EYE_HEIGHT_M, 20.0], [-11.8, 0.25 - EYE_HEIGHT_M, 30.0]],
            dtype=np.float32,
        )
        self._dist_pts_rel = np.ascontiguousarray(dist_pts, dtype=np.float32)
        self._dist_cam_buf = np.empty_like(self._dist_pts_rel)

        # Valorant Calibration & First-Person Camera State
        self.sensitivity = 0.40
        self.dpi = 800
        self.mode_idx = max(0, min(len(MODES) - 1, int(initial_mode_idx)))
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.recoil_pitch = 0.0
        self.hitmarker_timer = 0.0
        self.hitmarker_color = RADIANT_CYAN
        self.flash_blind_alpha = 0.0

        # Procedural Drill Seed & RNG
        self.drill_seed = random.randint(1000, 99999)
        self.rng = random.Random(self.drill_seed)
        self.weak_side = load_weak_side_from_telemetry()

        # Session State
        self.drill_active = False
        self.drill_duration = 30.0
        self.drill_start_time = 0.0
        self.score = 0
        self.hits = 0
        self.clicks = 0
        self.overshoots = 0
        self.flashes_dodged = 0
        self.tracking_on_sec = 0.0
        self.tracking_total_sec = 0.0
        self.survival_wave = 1
        self.ttd_history: List[int] = []
        self.recent_log: List[str] = []
        self.last_summary: Optional[Dict[str, Any]] = None

        # Active 3D Entities
        self.targets: List[Target3D] = []
        self.pillars: List[Pillar3D] = []
        self.flash_orb: Optional[FlashOrb3D] = None
        self.particles: List[Particle3D] = []
        self.popups: List[FloatingPopup] = []

        # Rolling FPS telemetry
        self.measured_fps = 144.0

    def _update_focal(self) -> None:
        self.cx = self.width * 0.5
        self.cy = self.height * 0.5
        self.focal = (self.width * 0.5) / math.tan(math.radians(VALORANT_HFOV_DEG * 0.5))

    def optimize_surfaces_for_display(self) -> None:
        """Converts cached surfaces with .convert_alpha() / .convert() once a display exists."""
        if not pygame.display.get_surface():
            return
        for bank in (self._glow_crimson_bank, self._glow_cyan_bank, self._glow_amber_bank):
            for sz, sp in bank.items():
                bank[sz] = sp.convert_alpha()
        self._blind_surf = self._blind_surf.convert()
        self._surf_title = self._surf_title.convert_alpha()
        self._surf_idle_prompt = self._surf_idle_prompt.convert_alpha()
        for k, s in self._dist_marker_surfs.items():
            self._dist_marker_surfs[k] = s.convert_alpha()

    def resize(self, width: int, height: int) -> None:
        w = max(640, int(width))
        h = max(420, int(height))
        if w == self.width and h == self.height:
            return
        self.width, self.height = w, h
        self.surface = pygame.Surface((self.width, self.height))
        self._blind_surf = pygame.Surface((self.width, self.height))
        self._blind_surf.fill((255, 245, 210))
        if pygame.display.get_surface():
            self._blind_surf = self._blind_surf.convert()
        self._update_focal()

    @property
    def current_mode(self) -> str:
        return MODES[self.mode_idx]

    @property
    def edpi(self) -> int:
        return int(round(self.dpi * self.sensitivity))

    @property
    def yaw_per_count(self) -> float:
        return self.sensitivity * VALORANT_YAW_MULT

    # Legacy alias kept for Hub compatibility
    @property
    def yaw_deg_per_count(self) -> float:
        return self.yaw_per_count

    def _get_cached_text(
        self, key: str, text: str, font: pygame.font.Font, color: Tuple[int, int, int]
    ) -> pygame.Surface:
        cached = self._hud_cache.get(key)
        if cached is not None and cached[0] == text:
            return cached[1]
        surf = font.render(text, True, color)
        self._hud_cache[key] = (text, surf)
        return surf

    def _play_sound(self, name: str) -> None:
        snd = self._sounds.get(name)
        if snd is not None:
            try:
                snd.play()
            except Exception:
                pass

    # -----------------------------------------------------------------
    # VECTORIZED 3D-TO-2D PERSPECTIVE PROJECTION
    # -----------------------------------------------------------------
    def _camera_matrix(self) -> np.ndarray:
        """Builds world->camera rotation matrix for current FPS yaw + pitch + recoil."""
        yaw_rad = math.radians(self.yaw_deg)
        pitch_rad = math.radians(self.pitch_deg + self.recoil_pitch)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

        # Yaw around world Y (right-handed camera looking down +Z)
        r_yaw = np.array(
            [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]],
            dtype=np.float32,
        )
        # Pitch around camera X (positive pitch looks UP)
        r_pitch = np.array(
            [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]],
            dtype=np.float32,
        )
        return r_pitch @ r_yaw

    def project_points_rel(
        self,
        pts_rel: np.ndarray,
        rot_t: np.ndarray,
        out_cam: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero-copy batch projection of eye-relative `(N, 3)` vertices via pre-allocated buffer."""
        if out_cam is not None:
            np.matmul(pts_rel, rot_t, out=out_cam)
            cam = out_cam
        else:
            cam = pts_rel @ rot_t
        z = cam[:, 2]
        safe_z = np.where(z > 0.25, z, 0.25)
        u = self.cx + (cam[:, 0] / safe_z) * self.focal
        v = self.cy - (cam[:, 1] / safe_z) * self.focal
        return u, v, z

    def project_points(self, pts_world: np.ndarray, rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch-projects `(N, 3)` world coordinates -> `(u, v, z_cam)` via NumPy."""
        rel = pts_world.copy()
        rel[:, 1] -= EYE_HEIGHT_M
        return self.project_points_rel(rel, rot.T)

    def project_single(self, x: float, y: float, z: float, rot: np.ndarray) -> Tuple[float, float, float]:
        rx = x
        ry = y - EYE_HEIGHT_M
        rz = z
        cx = rot[0, 0] * rx + rot[0, 1] * ry + rot[0, 2] * rz
        cy = rot[1, 0] * rx + rot[1, 1] * ry + rot[1, 2] * rz
        cz = rot[2, 0] * rx + rot[2, 1] * ry + rot[2, 2] * rz
        if cz <= 0.25:
            return (-9999.0, -9999.0, cz)
        return (self.cx + (cx / cz) * self.focal, self.cy - (cy / cz) * self.focal, cz)

    # -----------------------------------------------------------------
    # CONTROLS & PROCEDURAL DRILL GENERATOR (`[G]` REGENERATE)
    # -----------------------------------------------------------------
    def set_mode(self, mode_idx: int) -> None:
        self.mode_idx = max(0, min(len(MODES) - 1, int(mode_idx)))
        if self.drill_active:
            self.generate_new_drill(start_immediately=True)
        else:
            self._prepare_procedural_stage()

    def adjust_sensitivity(self, delta: float) -> None:
        self.sensitivity = round(max(0.05, min(2.0, self.sensitivity + delta)), 2)

    def generate_new_drill(self, start_immediately: bool = True) -> int:
        """Regenerates a fresh procedural drill sequence with a new random seed."""
        self.drill_seed = random.randint(1000, 99999)
        self.rng = random.Random(self.drill_seed)
        self.weak_side = load_weak_side_from_telemetry()
        if start_immediately:
            self.start_drill(keep_seed=True)
        else:
            self._prepare_procedural_stage()
        return self.drill_seed

    def _prepare_procedural_stage(self) -> None:
        """Builds procedural cover pillars & initial target geometry for the active mode."""
        self.pillars.clear()
        self.targets.clear()
        self.flash_orb = None
        if self.current_mode == MODE_HEAD_CORRIDOR:
            # 3 procedural 3D cover pillars at varied depths & lateral lanes
            z_choices = sorted([self.rng.uniform(13.0, 17.5), self.rng.uniform(18.5, 22.5), self.rng.uniform(23.5, 27.5)])
            x_lanes = [-4.4, 0.0, 4.4]
            self.rng.shuffle(x_lanes)
            for px, pz in zip(x_lanes, z_choices):
                self.pillars.append(Pillar3D(x=px + self.rng.uniform(-0.8, 0.8), z=pz))

    def start_drill(self, keep_seed: bool = False) -> None:
        if not keep_seed:
            self.drill_seed = random.randint(1000, 99999)
            self.rng = random.Random(self.drill_seed)
        self.weak_side = load_weak_side_from_telemetry()

        self.drill_active = True
        self.drill_start_time = time.perf_counter()
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.recoil_pitch = 0.0
        self.flash_blind_alpha = 0.0
        self.score = 0
        self.hits = 0
        self.clicks = 0
        self.overshoots = 0
        self.flashes_dodged = 0
        self.tracking_on_sec = 0.0
        self.tracking_total_sec = 0.0
        self.survival_wave = 1
        self.ttd_history.clear()
        self.recent_log.clear()
        self.particles.clear()
        self.popups.clear()
        self.last_summary = None

        self._prepare_procedural_stage()
        self._spawn_drill_wave()

    def stop_drill(self, record_summary: bool = True) -> None:
        was_active = self.drill_active
        self.drill_active = False
        if was_active and record_summary and (self.hits > 0 or self.tracking_total_sec > 2.0):
            avg_ttd = int(sum(self.ttd_history) / len(self.ttd_history)) if self.ttd_history else 0
            acc = round((self.hits / self.clicks) * 100.0, 1) if self.clicks > 0 else 100.0
            track_pct = (
                round((self.tracking_on_sec / self.tracking_total_sec) * 100.0, 1)
                if self.tracking_total_sec > 0.1
                else 0.0
            )
            summary = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": self.current_mode,
                "seed": self.drill_seed,
                "avg_ttd_ms": avg_ttd,
                "accuracy_pct": acc,
                "overshoot_count": self.overshoots,
                "flashes_dodged": self.flashes_dodged,
                "tracking_pct": track_pct,
                "score": self.score,
                "hits": self.hits,
                "sensitivity": self.sensitivity,
                "edpi": self.edpi,
            }
            self.last_summary = summary
            save_arena_summary(summary)

        self.targets.clear()
        self.flash_orb = None
        self.flash_blind_alpha = 0.0

    def toggle_drill(self) -> None:
        if not self.drill_active:
            self.start_drill()
        else:
            self.stop_drill(record_summary=True)

    def _spawn_drill_wave(self) -> None:
        """Procedurally spawns 3D targets (and flash orbs) for the active drill mode."""
        now = time.perf_counter()
        self.targets.clear()
        self.flash_orb = None
        mode = self.current_mode

        if mode == MODE_FLICK_LAB:
            # 70% weak-side bias from reports/latest_telemetry.json at 12m–28m depth
            z = self.rng.uniform(12.0, 28.0)
            use_weak = self.rng.random() < 0.70
            side_sign = -1.0 if self.weak_side == "left" else 1.0
            if not use_weak:
                side_sign *= -1.0
            x = side_sign * self.rng.uniform(1.8, min(8.2, z * 0.34))
            y = EYE_HEIGHT_M + self.rng.uniform(-0.35, 0.45)
            self.targets.append(Target3D(x=x, y=y, z=z, head_r=0.22, spawn_time=now, start_yaw=self.yaw_deg))

        elif mode == MODE_HEAD_CORRIDOR:
            # Peek/strafe out from behind a procedural 3D pillar at exact Δy = 0 (EYE_HEIGHT_M)
            pillar = self.rng.choice(self.pillars) if self.pillars else Pillar3D(x=0.0, z=20.0)
            direction = self.rng.choice([-1.0, 1.0])
            start_x = pillar.x + direction * (pillar.half_w + 0.35)
            speed = direction * self.rng.uniform(2.8, 4.4)
            self.targets.append(
                Target3D(
                    x=start_x,
                    y=EYE_HEIGHT_M,
                    z=pillar.z + 0.75,
                    head_r=0.21,
                    spawn_time=now,
                    start_yaw=self.yaw_deg,
                    vx=speed,
                    x_min=max(-9.0, pillar.x - 4.2),
                    x_max=min(9.0, pillar.x + 4.2),
                )
            )

        elif mode == MODE_ANTIFLASH_3D:
            # Spawn peeking target + peripheral 3D flash orb requiring >90° camera turn within 320ms
            z = self.rng.uniform(15.0, 24.0)
            tx = self.rng.uniform(-4.5, 4.5)
            self.targets.append(Target3D(x=tx, y=EYE_HEIGHT_M, z=z, head_r=0.23, spawn_time=now, start_yaw=self.yaw_deg))
            if self.rng.random() < 0.65:
                f_angle_deg = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(20.0, 40.0)
                f_dist = self.rng.uniform(11.0, 16.0)
                fx = math.sin(math.radians(f_angle_deg)) * f_dist
                fz = math.cos(math.radians(f_angle_deg)) * f_dist
                self.flash_orb = FlashOrb3D(
                    x=fx,
                    y=EYE_HEIGHT_M + 0.85,
                    z=fz,
                    spawn_time=now,
                    origin_yaw_deg=f_angle_deg,
                    fuse_sec=0.32,
                )
                self._play_sound("flash_warn")

        elif mode == MODE_MICRO_CLUSTER:
            # Tight 3D cluster of 3–4 head targets requiring crisp micro-flicks
            count = self.rng.randint(3, 4)
            base_z = self.rng.uniform(15.0, 24.0)
            base_x = self.rng.uniform(-4.0, 4.0)
            base_y = EYE_HEIGHT_M + self.rng.uniform(-0.15, 0.25)
            for i in range(count):
                ox = (i - (count - 1) * 0.5) * self.rng.uniform(0.85, 1.25) + self.rng.uniform(-0.18, 0.18)
                oy = self.rng.uniform(-0.35, 0.35)
                oz = self.rng.uniform(-0.8, 0.8)
                self.targets.append(
                    Target3D(
                        x=base_x + ox,
                        y=max(0.85, base_y + oy),
                        z=max(10.0, base_z + oz),
                        head_r=0.19,
                        spawn_time=now,
                        start_yaw=self.yaw_deg,
                    )
                )

        elif mode == MODE_REACTIVE_TRACK:
            # Smoothly strafing 3D target with randomized AD-AD jiggle-peek direction switches
            z = self.rng.uniform(14.0, 22.0)
            self.targets.append(
                Target3D(
                    x=self.rng.uniform(-2.5, 2.5),
                    y=EYE_HEIGHT_M,
                    z=z,
                    head_r=0.25,
                    spawn_time=now,
                    start_yaw=self.yaw_deg,
                    vx=self.rng.choice([-3.4, 3.4]),
                    x_min=-6.5,
                    x_max=6.5,
                    switch_timer=self.rng.uniform(0.35, 0.85),
                    hp=999.0,
                    is_tracking=True,
                )
            )

        else:
            # MODE_SURVIVAL_RAMP: scales target count, speed, and depth dynamically with performance
            avg_ttd = int(sum(self.ttd_history) / len(self.ttd_history)) if self.ttd_history else 260
            acc = (self.hits / self.clicks) if self.clicks > 0 else 1.0
            self.survival_wave = 1 + (self.hits // 5)
            intensity = min(2.4, 0.8 + self.survival_wave * 0.18 + (0.35 if acc > 0.82 and avg_ttd < 260 else 0.0))
            n_targets = min(3, 1 + (self.survival_wave // 3))
            for _ in range(n_targets):
                z = self.rng.uniform(12.0, min(30.0, 18.0 + self.survival_wave * 2.0))
                x = self.rng.uniform(-min(8.5, z * 0.35), min(8.5, z * 0.35))
                vx = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(1.5, 3.6) * intensity if self.survival_wave >= 2 else 0.0
                self.targets.append(
                    Target3D(
                        x=x,
                        y=EYE_HEIGHT_M + self.rng.uniform(-0.22, 0.32),
                        z=z,
                        head_r=max(0.16, 0.23 - self.survival_wave * 0.008),
                        spawn_time=now,
                        start_yaw=self.yaw_deg,
                        vx=vx,
                        x_min=-8.8,
                        x_max=8.8,
                    )
                )

    # -----------------------------------------------------------------
    # FIRST-PERSON CAMERA LOOK & SHOOTING INPUT
    # -----------------------------------------------------------------
    def handle_relative_look(self, dx: float, dy: float) -> None:
        """Applies exact Valorant sensitivity math (Yaw/Pitch = delta * Sens * 0.07°)."""
        if not self.drill_active:
            return
        self.yaw_deg = max(-165.0, min(165.0, self.yaw_deg + dx * self.sensitivity * VALORANT_YAW_MULT))
        self.pitch_deg = max(-45.0, min(45.0, self.pitch_deg - dy * self.sensitivity * VALORANT_YAW_MULT))

        # Check horizontal overshoot reversal on active static flick targets
        for t in self.targets:
            if t.is_tracking:
                continue
            target_yaw = math.degrees(math.atan2(t.x, max(0.5, t.z)))
            dir_yaw = target_yaw - t.start_yaw
            margin = 3.2
            if dir_yaw < -4.0 and self.yaw_deg < target_yaw - margin:
                t.overshot = True
            elif dir_yaw > 4.0 and self.yaw_deg > target_yaw + margin:
                t.overshot = True

        # Check Anti-Flash >90° camera turn away from flash orb
        if self.flash_orb and not self.flash_orb.dodged and not self.flash_orb.detonated:
            ang_diff = abs(self.yaw_deg - self.flash_orb.origin_yaw_deg)
            if ang_diff >= 90.0:
                self.flash_orb.dodged = True
                self.flashes_dodged += 1
                self.score += 120
                self._play_sound("dodge_ok")
                self.recent_log.insert(0, f"[3D FLASH DODGED] {int(ang_diff)}° Turn OK!")
                self.recent_log = self.recent_log[:6]

    def handle_mouse_move(self, x: float, y: float) -> None:
        """Fallback absolute pointer look if mouse grab isn't active."""
        if not self.drill_active:
            return
        # Map canvas coordinates softly to camera yaw/pitch if relative look isn't used
        nx = (x - self.cx) / max(1.0, self.cx)
        ny = (y - self.cy) / max(1.0, self.cy)
        self.yaw_deg = max(-120.0, min(120.0, nx * 95.0))
        self.pitch_deg = max(-35.0, min(35.0, -ny * 32.0))

    def handle_click(self, x: Optional[float] = None, y: Optional[float] = None) -> None:
        if not self.drill_active:
            self.start_drill()
            return

        now = time.perf_counter()
        self.clicks += 1
        # Crisp tactile micro-recoil kick
        self.recoil_pitch = min(4.5, self.recoil_pitch + 1.35)
        self._play_sound("shot")

        rot = self._camera_matrix()
        # Sort front-to-back so nearest target wins ray hit
        ordered = sorted(self.targets, key=lambda t: t.z)

        for idx, t in enumerate(ordered):
            if t.is_tracking:
                continue
            sx, sy, cz = self.project_single(t.x, t.y, t.z, rot)
            if cz <= 0.4:
                continue
            head_px = max(6.0, (t.head_r / cz) * self.focal)
            torso_h = (0.82 / cz) * self.focal
            torso_w = (0.38 / cz) * self.focal

            dist_head = math.hypot(self.cx - sx, self.cy - sy)
            dy_px = self.cy - sy  # vertical offset from head center

            hit_head = dist_head <= head_px + 4.0
            hit_torso = (
                abs(self.cx - sx) <= torso_w * 0.55
                and (sy + head_px * 0.6) <= self.cy <= (sy + head_px + torso_h)
            )

            if hit_head or hit_torso:
                ttd_ms = int((now - t.spawn_time) * 1000)
                self.hits += 1
                self.ttd_history.append(ttd_ms)

                if hit_head:
                    pts = 75 if t.overshot else 100
                    tag = "OVERSHOOT" if t.overshot else "HEADSHOT"
                    col = SPIKE_AMBER if t.overshot else RADIANT_CYAN
                    self._play_sound("headshot")
                else:
                    pts = 50
                    tag = "BODY"
                    col = HOUND_CRIMSON
                    self._play_sound("body")

                if t.overshot:
                    self.overshoots += 1
                self.score += pts
                self.hitmarker_timer = 0.14
                self.hitmarker_color = col

                self.recent_log.insert(0, f"#{self.hits}: {ttd_ms}ms | Δy {dy_px:+.0f}px [{tag}]")
                self.recent_log = self.recent_log[:6]
                # Pre-render popup surface ONCE on hit (never font.render inside 144 FPS loop!)
                pop_surf = self.font_small.render(f"{ttd_ms}ms  Δy {dy_px:+.0f}", True, col)
                self.popups.append(FloatingPopup(pop_surf, sx, sy - head_px - 10, 0.65))
                self._spawn_particles(t.x, t.y, t.z, col, count=14)

                self.targets.remove(t)
                if not self.targets:
                    self._spawn_drill_wave()
                return

    def _spawn_particles(self, x: float, y: float, z: float, color: Tuple[int, int, int], count: int = 12) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            spd = self.rng.uniform(1.2, 4.2)
            self.particles.append(
                Particle3D(
                    x=x,
                    y=y,
                    z=z,
                    vx=math.cos(ang) * spd,
                    vy=self.rng.uniform(0.8, 3.6),
                    vz=math.sin(ang) * spd * 0.6,
                    color=color,
                    life=0.38,
                    max_life=0.38,
                )
            )

    # -----------------------------------------------------------------
    # 144 FPS UPDATE LOOP (STRICT `dt <= 0.05` CLAMPING)
    # -----------------------------------------------------------------
    def update(self, dt: float) -> None:
        raw_dt = float(dt)
        if raw_dt > 0.0005:
            inst_fps = min(240.0, 1.0 / raw_dt)
            self.measured_fps = self.measured_fps * 0.90 + inst_fps * 0.10

        dt = min(max(raw_dt, 0.0), 0.05)
        now = time.perf_counter()

        # Recoil recovery & hitmarker decay
        if self.recoil_pitch > 0.001:
            self.recoil_pitch *= math.exp(-18.0 * dt)
        else:
            self.recoil_pitch = 0.0

        if self.hitmarker_timer > 0.0:
            self.hitmarker_timer = max(0.0, self.hitmarker_timer - dt)

        if self.flash_blind_alpha > 0.0:
            self.flash_blind_alpha = max(0.0, self.flash_blind_alpha - 260.0 * dt)

        # Update 3D particles
        if self.particles:
            alive_p: List[Particle3D] = []
            for p in self.particles:
                p.life -= dt
                if p.life > 0.0:
                    p.x += p.vx * dt
                    p.y += p.vy * dt
                    p.z += p.vz * dt
                    p.vy -= 9.5 * dt
                    alive_p.append(p)
            self.particles = alive_p

        # Update floating TTD / Δy popups
        if self.popups:
            alive_pop: List[FloatingPopup] = []
            for pop in self.popups:
                pop.life -= dt
                if pop.life > 0.0:
                    pop.sy -= 42.0 * dt
                    alive_pop.append(pop)
            self.popups = alive_pop

        if not self.drill_active:
            return

        # 30-second drill timer (Survival Ramp runs 45s)
        dur = 45.0 if self.current_mode == MODE_SURVIVAL_RAMP else self.drill_duration
        if (now - self.drill_start_time) >= dur:
            self.stop_drill(record_summary=True)
            return

        # Update Flash Orb fuse in Anti-Flash 3D Turn
        if self.flash_orb and not self.flash_orb.dodged and not self.flash_orb.detonated:
            if (now - self.flash_orb.spawn_time) >= self.flash_orb.fuse_sec:
                self.flash_orb.detonated = True
                ang_diff = abs(self.yaw_deg - self.flash_orb.origin_yaw_deg)
                if ang_diff < 90.0:
                    self.flash_blind_alpha = 205.0
                    self.recent_log.insert(0, f"[FLASHED!] Only turned {int(ang_diff)}° (<90°)")
                    self.recent_log = self.recent_log[:6]

        # Update 3D Targets & Reactive Tracking
        rot = self._camera_matrix() if self.current_mode == MODE_REACTIVE_TRACK else None
        for t in self.targets:
            if t.vx != 0.0:
                t.x += t.vx * dt
                if t.x < t.x_min or t.x > t.x_max:
                    t.vx *= -1.0
                    t.x = max(t.x_min, min(t.x_max, t.x))

            if t.is_tracking and rot is not None:
                t.switch_timer -= dt
                if t.switch_timer <= 0.0:
                    t.vx = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(2.6, 5.2)
                    t.switch_timer = self.rng.uniform(0.28, 0.80)
                self.tracking_total_sec += dt
                sx, sy, cz = self.project_single(t.x, t.y, t.z, rot)
                if cz > 0.4:
                    rad_px = max(10.0, (t.head_r / cz) * self.focal)
                    if math.hypot(self.cx - sx, self.cy - sy) <= rad_px + 8.0:
                        self.tracking_on_sec += dt
                        self.score += int(round(120 * dt))

    # -----------------------------------------------------------------
    # 144 FPS 3D RENDERER (VECTORIZED ROOM + DEPTH-SORTED ENTITIES)
    # -----------------------------------------------------------------
    def render(self, target_surf: Optional[pygame.Surface] = None) -> pygame.Surface:
        surf = target_surf if target_surf is not None else self.surface
        w, h = self.width, self.height
        surf.fill(BG_OBSIDIAN)

        rot = self._camera_matrix()
        rot_t = np.ascontiguousarray(rot.T)

        # 1. Batch-project ALL 3D shooting range segments with ZERO array copies
        u0, v0, z0 = self.project_points_rel(self._room_p0_rel, rot_t, self._cam_buf0)
        u1, v1, z1 = self.project_points_rel(self._room_p1_rel, rot_t, self._cam_buf1)
        for i in range(len(self._room_cols)):
            if z0[i] > 0.4 and z1[i] > 0.4:
                pygame.draw.line(surf, self._room_cols[i], (int(u0[i]), int(v0[i])), (int(u1[i]), int(v1[i])), 1)

        # 2. Project 10m / 20m / 30m distance markers
        du, dv, dz = self.project_points_rel(self._dist_pts_rel, rot_t, self._dist_cam_buf)
        for idx, dist_m in enumerate((10, 20, 30)):
            if dz[idx] > 0.5 and 0 <= du[idx] <= w and 50 <= dv[idx] <= h - 42:
                surf.blit(self._dist_marker_surfs[dist_m], (int(du[idx]), int(dv[idx])))

        # 3. Depth-sorted 3D draw list (cover pillars, targets, flash orb, particles)
        draw_items: List[Tuple[float, str, Any]] = []
        for pil in self.pillars:
            _, _, cz = self.project_single(pil.x, 1.0, pil.z, rot)
            if cz > 0.5:
                draw_items.append((cz, "pillar", pil))
        for tgt in self.targets:
            _, _, cz = self.project_single(tgt.x, tgt.y, tgt.z, rot)
            if cz > 0.5:
                draw_items.append((cz, "target", tgt))
        if self.flash_orb and not self.flash_orb.dodged and not self.flash_orb.detonated:
            _, _, cz = self.project_single(self.flash_orb.x, self.flash_orb.y, self.flash_orb.z, rot)
            if cz > 0.5:
                draw_items.append((cz, "flash", self.flash_orb))

        # Back-to-front painter's sort
        draw_items.sort(key=lambda item: item[0], reverse=True)

        for cz, kind, obj in draw_items:
            if kind == "pillar":
                self._draw_pillar_3d(surf, obj, rot)
            elif kind == "target":
                self._draw_target_3d(surf, obj, rot)
            elif kind == "flash":
                self._draw_flash_3d(surf, obj, rot)

        # 4. Vectorized 3D Hit Particles
        if self.particles:
            p_arr = np.asarray([[p.x, p.y, p.z] for p in self.particles], dtype=np.float32)
            pu, pv, pz = self.project_points(p_arr, rot)
            for idx, p in enumerate(self.particles):
                if pz[idx] > 0.4:
                    rad = max(2, int((0.06 / pz[idx]) * self.focal * (p.life / p.max_life)))
                    pygame.draw.circle(surf, p.color, (int(pu[idx]), int(pv[idx])), rad)

        # 5. Blit Pre-Rendered Floating TTD / Δy Popups (ZERO font.render in render loop!)
        for pop in self.popups:
            surf.blit(pop.surf, (int(pop.sx - pop.surf.get_width() * 0.5), int(pop.sy)))

        # 6. Anti-Flash Blind Screen Tint using Pre-Allocated Surface (ZERO per-frame Surface alloc!)
        if self.flash_blind_alpha > 4.0:
            self._blind_surf.set_alpha(int(min(220, self.flash_blind_alpha)))
            surf.blit(self._blind_surf, (0, 0))

        # 7. Idle / Post-Drill Summary Overlay
        if not self.drill_active:
            self._draw_idle_or_summary_card(surf)

        # 8. HUD Bar & Center First-Person Reticle
        self._draw_hud(surf)
        self._draw_crosshair(surf)
        return surf

    def _draw_pillar_3d(self, surf: pygame.Surface, pil: Pillar3D, rot: np.ndarray) -> None:
        bl = self.project_single(pil.x - pil.half_w, 0.0, pil.z, rot)
        br = self.project_single(pil.x + pil.half_w, 0.0, pil.z, rot)
        tl = self.project_single(pil.x - pil.half_w, pil.height, pil.z, rot)
        tr = self.project_single(pil.x + pil.half_w, pil.height, pil.z, rot)
        if min(bl[2], br[2], tl[2], tr[2]) <= 0.4:
            return
        poly = [(int(bl[0]), int(bl[1])), (int(br[0]), int(br[1])), (int(tr[0]), int(tr[1])), (int(tl[0]), int(tl[1]))]
        pygame.draw.polygon(surf, (22, 27, 40), poly)
        pygame.draw.polygon(surf, (58, 72, 102), poly, 2)
        # Eye-level reference stripe across pillar
        el = self.project_single(pil.x - pil.half_w, EYE_HEIGHT_M, pil.z, rot)
        er = self.project_single(pil.x + pil.half_w, EYE_HEIGHT_M, pil.z, rot)
        pygame.draw.line(surf, RADIANT_CYAN_DIM, (int(el[0]), int(el[1])), (int(er[0]), int(er[1])), 2)

    def _draw_target_3d(self, surf: pygame.Surface, t: Target3D, rot: np.ndarray) -> None:
        sx, sy, cz = self.project_single(t.x, t.y, t.z, rot)
        if cz <= 0.4:
            return
        head_r = max(5, int((t.head_r / cz) * self.focal))
        torso_w = max(8, int((0.40 / cz) * self.focal))
        torso_h = max(14, int((0.86 / cz) * self.focal))

        # Torso silhouette below head
        torso_rect = pygame.Rect(int(sx - torso_w * 0.5), int(sy + head_r + 2), torso_w, torso_h)
        pygame.draw.rect(surf, (42, 20, 28), torso_rect, border_radius=max(3, torso_w // 5))
        pygame.draw.rect(surf, HOUND_CRIMSON_DARK, torso_rect, 2, border_radius=max(3, torso_w // 5))

        # Pre-rendered alpha glow halo mipmap (ZERO per-frame transform.scale!)
        bank = self._glow_cyan_bank if t.is_tracking else self._glow_crimson_bank
        glow_sp = _pick_glow_sprite(bank, max(20, int(head_r * 3.4)))
        surf.blit(glow_sp, (int(sx - glow_sp.get_width() * 0.5), int(sy - glow_sp.get_height() * 0.5)))

        # Crisp 3D Head Sphere
        head_col = RADIANT_CYAN if t.is_tracking else HOUND_CRIMSON
        pygame.draw.circle(surf, head_col, (int(sx), int(sy)), head_r)
        pygame.draw.circle(surf, TEXT_WHITE, (int(sx), int(sy)), head_r, 2)
        pygame.draw.circle(surf, RADIANT_CYAN if not t.is_tracking else TEXT_WHITE, (int(sx), int(sy)), max(2, head_r // 4))

    def _draw_flash_3d(self, surf: pygame.Surface, fl: FlashOrb3D, rot: np.ndarray) -> None:
        sx, sy, cz = self.project_single(fl.x, fl.y, fl.z, rot)
        if cz <= 0.4:
            return
        r = max(12, int((0.48 / cz) * self.focal))
        glow_sp = _pick_glow_sprite(self._glow_amber_bank, max(32, int(r * 3.8)))
        surf.blit(glow_sp, (int(sx - glow_sp.get_width() * 0.5), int(sy - glow_sp.get_height() * 0.5)))
        pygame.draw.circle(surf, SPIKE_AMBER, (int(sx), int(sy)), r)
        pygame.draw.circle(surf, TEXT_WHITE, (int(sx), int(sy)), max(4, r // 2))
        lbl = self._get_cached_text("flash_cue", "FLASH! TURN >90°!", self.font_hud, SPIKE_AMBER)
        surf.blit(lbl, (int(sx - lbl.get_width() * 0.5), int(sy - r - 22)))

    def _draw_idle_or_summary_card(self, surf: pygame.Surface) -> None:
        cx, cy = int(self.cx), int(self.cy)
        card_w = min(self.width - 60, 680)
        card_h = 186 if self.last_summary else 124
        rect = pygame.Rect(cx - card_w // 2, cy - card_h // 2, card_w, card_h)
        pygame.draw.rect(surf, BG_GUNMETAL, rect, border_radius=12)
        pygame.draw.rect(surf, GLASS_EDGE, rect, 1, border_radius=12)
        pygame.draw.line(surf, HOUND_CRIMSON, (rect.x + 12, rect.y), (rect.right - 12, rect.y), 2)

        if self.last_summary:
            s = self.last_summary
            hdr = self._get_cached_text(
                "sum_hdr",
                f"DRILL COMPLETE  //  {s['mode']}  (SEED #{s['seed']})",
                self.font_title,
                RADIANT_CYAN,
            )
            line1 = self._get_cached_text(
                "sum_l1",
                f"SCORE: {s['score']}   |   AVG TTD: {s['avg_ttd_ms']}ms   |   ACC: {s['accuracy_pct']}%   |   OVERSHOOTS: {s['overshoot_count']}",
                self.font_hud,
                TEXT_WHITE,
            )
            extra = (
                f"TRACKING: {s['tracking_pct']}%"
                if s["mode"] == MODE_REACTIVE_TRACK
                else f"FLASHES DODGED: {s['flashes_dodged']}   |   Saved to reports/arena_history.json"
            )
            line2 = self._get_cached_text("sum_l2", extra, self.font_small, SPIKE_AMBER)
            hint = self._get_cached_text(
                "sum_hint",
                "CLICK / [SPACE] TO RUN AGAIN   |   [G] GENERATE NEW DRILL   |   [1-6] SWITCH MODE",
                self.font_small,
                TEXT_MUTED,
            )
            surf.blit(hdr, (cx - hdr.get_width() // 2, rect.y + 20))
            surf.blit(line1, (cx - line1.get_width() // 2, rect.y + 66))
            surf.blit(line2, (cx - line2.get_width() // 2, rect.y + 100))
            surf.blit(hint, (cx - hint.get_width() // 2, rect.y + 138))
        else:
            sub_txt = f"MODE [{self.mode_idx + 1}/6]: {self.current_mode}  |  SEED #{self.drill_seed}  |  WEAK BIAS: {self.weak_side.upper()}"
            sub = self._get_cached_text("idle_sub", sub_txt, self.font_hud, RADIANT_CYAN)
            surf.blit(self._surf_idle_prompt, (cx - self._surf_idle_prompt.get_width() // 2, rect.y + 28))
            surf.blit(sub, (cx - sub.get_width() // 2, rect.y + 72))

    def _draw_hud(self, surf: pygame.Surface) -> None:
        w, h = self.width, self.height
        pygame.draw.rect(surf, BG_GUNMETAL, (0, 0, w, 54))
        pygame.draw.line(surf, GLASS_EDGE, (0, 0), (w, 0), 1)
        pygame.draw.line(surf, HOUND_CRIMSON, (0, 54), (w, 54), 2)
        surf.blit(self._surf_title, (16, 14))

        dur = 45.0 if self.current_mode == MODE_SURVIVAL_RAMP else self.drill_duration
        rem = max(0.0, dur - (time.perf_counter() - self.drill_start_time)) if self.drill_active else dur
        avg_ttd = int(sum(self.ttd_history) / len(self.ttd_history)) if self.ttd_history else 0
        acc = int((self.hits / self.clicks) * 100) if self.clicks > 0 else 100

        if self.current_mode == MODE_REACTIVE_TRACK:
            tr_pct = int((self.tracking_on_sec / self.tracking_total_sec) * 100) if self.tracking_total_sec > 0.1 else 0
            stats_txt = f"TIME {rem:04.1f}s  |  SCORE {self.score}  |  TRACK {tr_pct}%  |  YAW {self.yaw_deg:+.1f}°  |  SEED #{self.drill_seed}"
        else:
            stats_txt = (
                f"TIME {rem:04.1f}s  |  SCORE {self.score}  |  TTD {avg_ttd}ms  |  "
                f"ACC {acc}%  |  OVR {self.overshoots}  |  SEED #{self.drill_seed}"
            )
        st = self._get_cached_text("hud_stats", stats_txt, self.font_hud, RADIANT_CYAN)
        surf.blit(st, (max(290, w - st.get_width() - 18), 18))

        # Bottom Controls Bar
        pygame.draw.rect(surf, BG_GUNMETAL, (0, h - 38, w, 38))
        pygame.draw.line(surf, GLASS_EDGE, (0, h - 38), (w, h - 38), 1)
        ctrl_txt = (
            f"[1-6] Mode: {self.current_mode}  |  [G] New Seed  |  "
            f"[UP/DOWN] Sens {self.sensitivity:.2f} ({self.edpi} eDPI / {self.yaw_per_count:.4f}°/ct)  |  [SPACE] Start/Stop  [ESC] Unlock"
        )
        ct = self._get_cached_text("hud_ctrl", ctrl_txt, self.font_small, TEXT_MUTED)
        surf.blit(ct, (14, h - 25))

        for idx, entry in enumerate(self.recent_log):
            col = SPIKE_AMBER if ("OVERSHOOT" in entry or "FLASHED" in entry) else RADIANT_CYAN
            ls = self._get_cached_text(f"log_{idx}", entry, self.font_small, col)
            surf.blit(ls, (16, 66 + idx * 17))

    def _draw_crosshair(self, surf: pygame.Surface) -> None:
        cx, cy = int(self.cx), int(self.cy)
        # Outlined center FPS crosshair
        pygame.draw.line(surf, BG_OBSIDIAN, (cx - 10, cy), (cx - 2, cy), 4)
        pygame.draw.line(surf, BG_OBSIDIAN, (cx + 2, cy), (cx + 10, cy), 4)
        pygame.draw.line(surf, BG_OBSIDIAN, (cx, cy - 10), (cx, cy - 2), 4)
        pygame.draw.line(surf, BG_OBSIDIAN, (cx, cy + 2), (cx, cy + 10), 4)
        pygame.draw.line(surf, RADIANT_CYAN, (cx - 9, cy), (cx - 3, cy), 2)
        pygame.draw.line(surf, RADIANT_CYAN, (cx + 3, cy), (cx + 9, cy), 2)
        pygame.draw.line(surf, RADIANT_CYAN, (cx, cy - 9), (cx, cy - 3), 2)
        pygame.draw.line(surf, RADIANT_CYAN, (cx, cy + 3), (cx, cy + 9), 2)

        # Crisp diagonal hit-marker flash
        if self.hitmarker_timer > 0.0:
            col = self.hitmarker_color
            pygame.draw.line(surf, col, (cx - 12, cy - 12), (cx - 5, cy - 5), 2)
            pygame.draw.line(surf, col, (cx + 5, cy - 5), (cx + 12, cy - 12), 2)
            pygame.draw.line(surf, col, (cx - 12, cy + 12), (cx - 5, cy + 5), 2)
            pygame.draw.line(surf, col, (cx + 5, cy + 5), (cx + 12, cy + 12), 2)


# =====================================================================
# 6. STANDALONE 144 FPS FIRST-PERSON WINDOW WRAPPER
# =====================================================================
class AimhoundTrainerApp:
    """Standalone 144FPS 3D first-person desktop window for AIMHOUND Trainer."""

    def __init__(self, initial_mode_idx: int = 0) -> None:
        pygame.init()
        pygame.display.set_caption("AIMHOUND // 3D HOUND ARENA (144FPS)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.engine = HoundArenaEngine(width=WIDTH, height=HEIGHT, initial_mode_idx=initial_mode_idx)
        self.engine.optimize_surfaces_for_display()
        self.running = True

    @property
    def mode_idx(self) -> int:
        return self.engine.mode_idx

    @mode_idx.setter
    def mode_idx(self, value: int) -> None:
        self.engine.set_mode(value)

    @property
    def edpi(self) -> int:
        return self.engine.edpi

    def start_drill(self) -> None:
        self.engine.start_drill()
        pygame.event.set_grab(True)
        pygame.mouse.set_visible(False)
        pygame.mouse.get_rel()

    def stop_drill(self) -> None:
        self.engine.stop_drill(record_summary=True)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.engine.drill_active:
                        self.stop_drill()
                    else:
                        self.running = False
                elif event.key == pygame.K_SPACE:
                    if self.engine.drill_active:
                        self.stop_drill()
                    else:
                        self.start_drill()
                elif event.key == pygame.K_g:
                    self.engine.generate_new_drill(start_immediately=True)
                    pygame.event.set_grab(True)
                    pygame.mouse.set_visible(False)
                    pygame.mouse.get_rel()
                elif pygame.K_1 <= event.key <= pygame.K_6:
                    self.engine.set_mode(event.key - pygame.K_1)
                elif event.key == pygame.K_UP:
                    self.engine.adjust_sensitivity(0.01)
                elif event.key == pygame.K_DOWN:
                    self.engine.adjust_sensitivity(-0.01)
            elif event.type == pygame.MOUSEMOTION:
                if self.engine.drill_active:
                    dx, dy = event.rel
                    self.engine.handle_relative_look(dx, dy)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not self.engine.drill_active:
                    self.start_drill()
                else:
                    self.engine.handle_click()

    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
                self.handle_events()
                self.engine.update(dt)
                if not self.engine.drill_active and pygame.event.get_grab():
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                self.engine.render(self.screen)
                pygame.display.flip()
        finally:
            pygame.event.set_grab(False)
            pygame.mouse.set_visible(True)
            pygame.quit()
        sys.exit(0)


def parse_mode_arg(argv: List[str]) -> int:
    for idx, arg in enumerate(argv):
        if arg == "--mode" and idx + 1 < len(argv):
            val = argv[idx + 1].strip().upper()
            if val.isdigit():
                return max(0, min(len(MODES) - 1, int(val)))
            if "HEAD" in val or "CORRIDOR" in val:
                return 1
            if "FLASH" in val:
                return 2
            if "CLUSTER" in val:
                return 3
            if "TRACK" in val:
                return 4
            if "SURVIVAL" in val:
                return 5
            return 0
    return 0


if __name__ == "__main__":
    AimhoundTrainerApp(initial_mode_idx=parse_mode_arg(sys.argv[1:])).run()
