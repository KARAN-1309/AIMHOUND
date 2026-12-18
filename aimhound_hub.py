"""
AIMHOUND // Unified Valorant AI Training Suite (aimhound_hub.py)
----------------------------------------------------------------
Optimized glassmorphic desktop suite combining:
  - 5-Second Frosted-Glass Boot Sequence with DirectML ONNX shader warm-up
  - HOME Command Center (true Gaussian-blurred `GlassCard` panels)
  - Merged 144Hz 3D First-Person THE HOUND ARENA (6 procedural drills + [G] seed)
  - Side-by-Side Synchronized Dual VOD Player (RAW | AIMHOUND CV VISION) with
    interactive event-marker timescale scrubber & 7 instant (<10ms) CV layer toggles
  - HOUND TUTOR AI Coach connected to both VOD telemetry & 3D Arena history
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Guard stdout/stderr BEFORE any library import for --windowed PyInstaller builds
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


def _dispatch_cli_modes() -> None:
    args = sys.argv[1:]
    if "--arena" in args:
        from aimhound_trainer import AimhoundTrainerApp, parse_mode_arg

        AimhoundTrainerApp(initial_mode_idx=parse_mode_arg(args)).run()
        sys.exit(0)

    if "--analyze" in args:
        idx = args.index("--analyze")
        if idx + 1 < len(args):
            from vod_analyzer import VodAnalyzer

            VodAnalyzer(run_warmup=True).analyze_video(args[idx + 1])
            sys.exit(0)


_dispatch_cli_modes()

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox

import customtkinter as ctk
import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

from aimhound_trainer import (
    FPS as ARENA_FPS,
    MODES as ARENA_MODES,
    HoundArenaEngine,
    init_pygame_headless,
)
from hound_tutor import QUICK_PROMPTS, HoundTutor
from vod_analyzer import (
    DEFAULT_CV_LAYERS,
    DRILL_MODE_FLICK,
    DualVodPlayer,
    ViewportBufferPool,
    VodAnalyzer,
    drill_mode_to_index,
    ensure_runtime_dirs,
    format_timestamp,
    get_models_dir,
    load_latest_telemetry,
    render_cv_overlay,
)

# =====================================================================
# 1. BRAND TOKENS & GLASSMORPHIC HELPERS
# =====================================================================
BG_OBSIDIAN = "#090A0F"
BG_GUNMETAL = "#111520"
BG_GLASS_FALLBACK = "#101420"
BG_ELEVATED = "#181E2E"
BG_HOVER = "#222A40"
BORDER_DARK = "#273047"
BORDER_GLASS = "#333F5C"
HOUND_CRIMSON = "#FF1E27"
HOUND_CRIMSON_HOVER = "#FF3B43"
HOUND_CRIMSON_PRESS = "#C8141C"
HOUND_CRIMSON_DIM = "#63141C"
RADIANT_CYAN = "#00F5D4"
RADIANT_CYAN_DARK = "#0A3834"
RADIANT_CYAN_HOVER = "#11544E"
SPIKE_AMBER = "#FFB800"
SMOKE_PURPLE = "#C05CFF"
TEXT_WHITE = "#F4F6F8"
TEXT_MUTED = "#9AA9C2"

MIN_BOOT_SECONDS = 5.0
SIDEBAR_WIDTH = 248

ARENA_PILL_SHORT = [
    "[1] FLICK",
    "[2] CORRIDOR",
    "[3] ANTI-FLASH",
    "[4] CLUSTER",
    "[5] TRACKING",
    "[6] SURVIVAL",
]

CV_LAYER_DEFS: List[Tuple[str, str, str]] = [
    ("enemy_hitboxes", "Enemy Hitboxes", HOUND_CRIMSON),
    ("teammates_objectives", "Teammates & Obj", "#98E068"),
    ("smokes_walls", "Smokes & Walls", SMOKE_PURPLE),
    ("flashes_traps", "Flashes & Traps", SPIKE_AMBER),
    ("confidence_labels", "Confidence Labels", TEXT_WHITE),
    ("preaim_dy_ruler", "Pre-Aim Δy Ruler", RADIANT_CYAN),
    ("roi_crop_box", "640×640 ROI Box", RADIANT_CYAN),
]


def resource_path(rel_path: str) -> Path:
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / rel_path)
    base_dir = Path(__file__).resolve().parent
    candidates.append(base_dir / rel_path)
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / rel_path)
    candidates.append(base_dir / Path(rel_path).name)
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def lerp_hex(hex_a: str, hex_b: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    ra, ga, ba = int(hex_a[1:3], 16), int(hex_a[3:5], 16), int(hex_a[5:7], 16)
    rb, gb, bb = int(hex_b[1:3], 16), int(hex_b[3:5], 16), int(hex_b[5:7], 16)
    return f"#{int(ra + (rb - ra) * t):02x}{int(ga + (gb - ga) * t):02x}{int(ba + (bb - ba) * t):02x}"


def hex_to_rgba(hex_col: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    return (int(hex_col[1:3], 16), int(hex_col[3:5], 16), int(hex_col[5:7], 16), alpha)


def crop_and_contain(pil_img: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
    rgba = pil_img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    return ImageOps.contain(rgba, target_size, Image.Resampling.LANCZOS)


def make_circular_avatar(pil_img: Image.Image, size: int, ring_color: Tuple[int, int, int, int]) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((1, 1, size - 2, size - 2), fill=(15, 19, 30, 255), outline=ring_color, width=max(2, size // 18))
    pad = max(3, size // 10)
    inner = size - pad * 2
    fitted = crop_and_contain(pil_img, (inner, inner))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((pad - 1, pad - 1, size - pad + 1, size - pad + 1), fill=255)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    layer.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2), fitted)
    canvas = Image.composite(layer, canvas, mask)
    ImageDraw.Draw(canvas).ellipse((1, 1, size - 2, size - 2), outline=ring_color, width=max(2, size // 22))
    return canvas


def build_frosted_panel_image(
    frosted_backdrop: Image.Image,
    rect: Tuple[int, int, int, int],
    accent_hex: Optional[str] = None,
    border_hex: str = "#384664",
    top_accent_h: int = 0,
    specular_alpha: int = 44,
) -> Image.Image:
    x, y, w, h = rect
    w = max(24, int(w))
    h = max(24, int(h))
    bw, bh = frosted_backdrop.size
    cx1 = max(0, min(bw - 1, int(x)))
    cy1 = max(0, min(bh - 1, int(y)))
    cx2 = max(cx1 + 1, min(bw, cx1 + w))
    cy2 = max(cy1 + 1, min(bh, cy1 + h))

    cropped = frosted_backdrop.crop((cx1, cy1, cx2, cy2))
    if cropped.size != (w, h):
        cropped = cropped.resize((w, h), Image.Resampling.BILINEAR)

    base = cropped.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    sheen_h = max(14, int(h * 0.34))
    for row in range(sheen_h):
        a = int((1.0 - row / sheen_h) * 15)
        if a > 0:
            draw.line([(0, row), (w - 1, row)], fill=(255, 255, 255, a))

    draw.rectangle((0, 0, w - 1, h - 1), outline=hex_to_rgba(border_hex, 155), width=1)
    draw.line([(1, 1), (w - 2, 1)], fill=(255, 255, 255, specular_alpha), width=1)
    if accent_hex and top_accent_h > 0:
        draw.rectangle((1, 1, w - 2, min(h - 2, top_accent_h)), fill=hex_to_rgba(accent_hex, 235))

    return Image.alpha_composite(base, overlay).convert("RGB")


class AssetCache:
    """Preloads and caches resized brand PNGs once during boot (zero disk reads on tab switches)."""

    def __init__(self) -> None:
        self.bg_raw: Optional[Image.Image] = None
        self.main_logo_raw: Optional[Image.Image] = None
        self.chatbot_logo_raw: Optional[Image.Image] = None

        self.boot_logo_pil: Optional[Image.Image] = None
        self.sidebar_logo_pil: Optional[Image.Image] = None
        self.tutor_hero_pil: Optional[Image.Image] = None
        self.tutor_bubble_pil: Optional[Image.Image] = None
        self.window_icon_pil: Optional[Image.Image] = None

        self._cached_size: Tuple[int, int] = (0, 0)
        self.full_sharp: Optional[Image.Image] = None
        self.full_frosted: Optional[Image.Image] = None

    def load_all(self) -> None:
        bg_path = resource_path("assets/BACKGROUND.png")
        main_path = resource_path("assets/MAIN LOGO.png")
        bot_path = resource_path("assets/CHATBOT LOGO.png")

        if self.bg_raw is None and bg_path.is_file():
            self.bg_raw = Image.open(bg_path).convert("RGB")
        if self.main_logo_raw is None and main_path.is_file():
            self.main_logo_raw = Image.open(main_path).convert("RGBA")
        if self.main_logo_raw is not None and self.boot_logo_pil is None:
            self.boot_logo_pil = crop_and_contain(self.main_logo_raw, (168, 168))
            self.sidebar_logo_pil = crop_and_contain(self.main_logo_raw, (42, 42))
            self.window_icon_pil = crop_and_contain(self.main_logo_raw, (64, 64))
        if self.chatbot_logo_raw is None and bot_path.is_file():
            self.chatbot_logo_raw = Image.open(bot_path).convert("RGBA")
        if self.chatbot_logo_raw is not None and self.tutor_hero_pil is None:
            self.tutor_hero_pil = make_circular_avatar(self.chatbot_logo_raw, 62, (255, 30, 39, 255))
            self.tutor_bubble_pil = make_circular_avatar(self.chatbot_logo_raw, 30, (255, 30, 39, 225))

    def ensure_window_backdrops(self, width: int, height: int) -> bool:
        if self.bg_raw is None:
            return False
        w = max(640, int(width))
        h = max(480, int(height))
        if abs(w - self._cached_size[0]) < 6 and abs(h - self._cached_size[1]) < 6 and self.full_frosted is not None:
            return False

        fitted = ImageOps.fit(self.bg_raw, (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        dark_veil = Image.new("RGB", (w, h), (9, 10, 15))
        sharp = Image.blend(dark_veil, fitted, 0.80)

        small_w, small_h = max(160, w // 2), max(120, h // 2)
        blurred = fitted.resize((small_w, small_h), Image.Resampling.BILINEAR)
        blurred = blurred.filter(ImageFilter.GaussianBlur(radius=9))
        blurred = blurred.resize((w, h), Image.Resampling.BILINEAR)
        frosted = Image.blend(blurred, Image.new("RGB", (w, h), (13, 17, 27)), 0.62)

        self.full_sharp = sharp
        self.full_frosted = frosted
        self._cached_size = (w, h)
        return True


class GlassCard(tk.Frame):
    """Frosted-glass card cropping its exact window region from the cached Gaussian-blurred backdrop."""

    def __init__(
        self,
        master: Any,
        accent_hex: Optional[str] = None,
        border_hex: str = BORDER_GLASS,
        top_accent_h: int = 0,
        specular_alpha: int = 46,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, bg=BG_GLASS_FALLBACK, bd=0, highlightthickness=0, **kwargs)
        self.accent_hex = accent_hex
        self.border_hex = border_hex
        self.top_accent_h = top_accent_h
        self.specular_alpha = specular_alpha
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._last_geom: Tuple[int, int, int, int] = (0, 0, 0, 0)

        self._bg_lbl = tk.Label(self, bg=BG_GLASS_FALLBACK, bd=0, highlightthickness=0)
        self._bg_lbl.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._bg_lbl.lower()

    def refresh_glass(self, root_win: tk.Misc, frosted_backdrop: Optional[Image.Image], force: bool = False) -> None:
        if frosted_backdrop is None or not self.winfo_ismapped():
            return
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 24 or h < 24:
            return
        rx = self.winfo_rootx() - root_win.winfo_rootx()
        ry = self.winfo_rooty() - root_win.winfo_rooty()
        geom = (rx, ry, w, h)
        if not force and geom == self._last_geom:
            return
        self._last_geom = geom
        panel_pil = build_frosted_panel_image(
            frosted_backdrop=frosted_backdrop,
            rect=geom,
            accent_hex=self.accent_hex,
            border_hex=self.border_hex,
            top_accent_h=self.top_accent_h,
            specular_alpha=self.specular_alpha,
        )
        self._photo = ImageTk.PhotoImage(panel_pil)
        self._bg_lbl.configure(image=self._photo)
        self._bg_lbl.lower()


# =====================================================================
# 2. MAIN UNIFIED SUITE APPLICATION
# =====================================================================
class AimhoundSuiteApp(ctk.CTk):
    """Unified AIMHOUND Suite (5s Boot + Home + 3D 144Hz Arena + Dual VOD Player + HOUND TUTOR)."""

    def __init__(self) -> None:
        super().__init__()
        ensure_runtime_dirs()

        ctk.set_appearance_mode("dark")
        self.title("AIMHOUND // VALORANT AI TRAINING SUITE")
        self.geometry("1280x800")
        self.minsize(1100, 720)
        self.configure(fg_color=BG_OBSIDIAN)

        available_fonts = {f.lower(): f for f in tkfont.families()}
        self.ui_family = available_fonts.get("chakra petch", "Segoe UI")
        self.mono_family = available_fonts.get("consolas", "Courier New")
        self._apply_window_icon()

        # Core Engines (preloaded on background thread during 5s boot screen)
        self.assets = AssetCache()
        self.analyzer: Optional[VodAnalyzer] = None
        self.dual_player: Optional[DualVodPlayer] = None
        self.tutor: Optional[HoundTutor] = None
        self.arena_engine: Optional[HoundArenaEngine] = None

        self.current_tab = "home"
        self.previous_tab = "home"
        self.boot_finished = False

        # Image caches & glass registry
        self._glass_cards: List[GlassCard] = []
        self._ctk_img_refs: List[Any] = []
        self._stage_bg_photo: Optional[ImageTk.PhotoImage] = None
        self._sidebar_bg_photo: Optional[ImageTk.PhotoImage] = None
        self._boot_bg_photo: Optional[ImageTk.PhotoImage] = None
        self._boot_glass_photo: Optional[ImageTk.PhotoImage] = None
        self._boot_logo_photo: Optional[ImageTk.PhotoImage] = None

        # 3D Arena loop + Win32 relative FPS mouse lock state
        self._arena_photo: Optional[ImageTk.PhotoImage] = None
        self._arena_running = False
        self._arena_mouse_locked = False
        self._arena_ignore_warp = False
        self._arena_last_tick = time.perf_counter()
        self._arena_after_id: Optional[str] = None
        self._arena_fps_tick = 0

        # Dual VOD Player UI state
        self._vod_layers: Dict[str, bool] = dict(DEFAULT_CV_LAYERS)
        self._vod_left_photo: Optional[ImageTk.PhotoImage] = None
        self._vod_right_photo: Optional[ImageTk.PhotoImage] = None
        self._vod_vp_size: Tuple[int, int] = (460, 260)
        self._vod_buf_pool = ViewportBufferPool()
        self._vod_poll_after_id: Optional[str] = None
        self._vod_marker_hitboxes: List[Tuple[float, float, int]] = []  # (x1, x2, frame_idx)
        self._last_toggle_ms: float = 0.0

        # General animation / resize state
        self._resize_after_id: Optional[str] = None
        self._glass_after_id: Optional[str] = None
        self._pulse_phase = 0.0
        self._last_win_size = (1280, 800)

        # Background VOD Scan state
        self._analysis_thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()
        self._progress_target = 0.0
        self._progress_display = 0.0

        # HOUND TUTOR state
        self._tutor_busy = False
        self._typing_bubble: Optional[ctk.CTkFrame] = None
        self._typing_dots_lbl: Optional[ctk.CTkLabel] = None
        self._typing_step = 0

        # Preload synchronization
        self._preload_stage = 0
        self._preload_done = threading.Event()

        self._build_boot_overlay()
        self.after(20, self._start_boot_sequence)

        self.bind("<Configure>", self._on_window_configure)
        self.protocol("WM_DELETE_WINDOW", self._on_close_app)

    # -----------------------------------------------------------------
    # FONTS, ICON & GLASS HELPERS
    # -----------------------------------------------------------------
    def _font(self, size: int, bold: bool = False, mono: bool = False) -> ctk.CTkFont:
        return ctk.CTkFont(family=self.mono_family if mono else self.ui_family, size=size, weight="bold" if bold else "normal")

    def _apply_window_icon(self) -> None:
        ico_path = resource_path("assets/aimhound.ico")
        if ico_path.is_file():
            try:
                self.iconbitmap(default=str(ico_path))
            except Exception:
                pass

    def _apply_photo_icon(self) -> None:
        if self.assets.window_icon_pil is not None:
            try:
                self._win_icon_photo = ImageTk.PhotoImage(self.assets.window_icon_pil)
                self.wm_iconphoto(True, self._win_icon_photo)
            except Exception:
                pass

    def _make_glass_card(
        self,
        parent: Any,
        accent_hex: Optional[str] = None,
        border_hex: str = BORDER_GLASS,
        top_accent_h: int = 0,
        specular_alpha: int = 46,
    ) -> GlassCard:
        card = GlassCard(
            parent,
            accent_hex=accent_hex,
            border_hex=border_hex,
            top_accent_h=top_accent_h,
            specular_alpha=specular_alpha,
        )
        self._glass_cards.append(card)
        return card

    def _schedule_glass_refresh(self, delay_ms: int = 25, force: bool = False) -> None:
        if self._glass_after_id is not None:
            try:
                self.after_cancel(self._glass_after_id)
            except Exception:
                pass
        self._glass_after_id = self.after(delay_ms, lambda: self._refresh_all_glass(force=force))

    def _refresh_all_glass(self, force: bool = False) -> None:
        self._glass_after_id = None
        if not hasattr(self, "shell"):
            return
        w = max(self.winfo_width(), 1280)
        h = max(self.winfo_height(), 800)
        rebuilt = self.assets.ensure_window_backdrops(w, h)
        if rebuilt or force:
            self._update_shell_backdrops(w, h)
        frosted = self.assets.full_frosted
        if frosted is None:
            return
        for card in self._glass_cards:
            try:
                card.refresh_glass(self, frosted, force=rebuilt or force)
            except Exception:
                pass

    def _update_shell_backdrops(self, w: int, h: int) -> None:
        if self.assets.full_sharp is None or self.assets.full_frosted is None:
            return
        sx1 = min(SIDEBAR_WIDTH, w - 100)
        stage_crop = self.assets.full_sharp.crop((sx1, 0, w, h))
        self._stage_bg_photo = ImageTk.PhotoImage(stage_crop)
        for lbl in self._stage_bg_labels:
            try:
                lbl.configure(image=self._stage_bg_photo)
            except Exception:
                pass

        sb_panel = build_frosted_panel_image(
            self.assets.full_frosted,
            rect=(0, 0, SIDEBAR_WIDTH, h),
            accent_hex=HOUND_CRIMSON,
            border_hex=BORDER_GLASS,
            top_accent_h=4,
            specular_alpha=36,
        )
        self._sidebar_bg_photo = ImageTk.PhotoImage(sb_panel)
        try:
            self.sidebar_bg_lbl.configure(image=self._sidebar_bg_photo)
            self.sidebar_bg_lbl.lower()
        except Exception:
            pass

    # -----------------------------------------------------------------
    # 5-SECOND FROSTED-GLASS BOOT SEQUENCE + DIRECTML SHADER WARM-UP
    # -----------------------------------------------------------------
    def _build_boot_overlay(self) -> None:
        self.boot_overlay = tk.Frame(self, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self.boot_overlay.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self.boot_canvas = tk.Canvas(self.boot_overlay, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self.boot_canvas.pack(fill="both", expand=True)

        w, h = 1280, 800
        cx, cy = w // 2, h // 2
        self._boot_cx, self._boot_cy = cx, cy

        bg_path = resource_path("assets/BACKGROUND.png")
        if bg_path.is_file():
            try:
                self.assets.bg_raw = Image.open(bg_path).convert("RGB")
                self.assets.ensure_window_backdrops(w, h)
                if self.assets.full_sharp is not None:
                    self._boot_bg_photo = ImageTk.PhotoImage(self.assets.full_sharp)
                if self.assets.full_frosted is not None:
                    glass_pil = build_frosted_panel_image(
                        self.assets.full_frosted,
                        rect=(cx - 300, cy - 222, 600, 444),
                        accent_hex=HOUND_CRIMSON,
                        border_hex="#47567A",
                        top_accent_h=3,
                        specular_alpha=68,
                    )
                    self._boot_glass_photo = ImageTk.PhotoImage(glass_pil)
            except Exception:
                pass

        logo_path = resource_path("assets/MAIN LOGO.png")
        if logo_path.is_file():
            try:
                self.assets.main_logo_raw = Image.open(logo_path).convert("RGBA")
                lg = crop_and_contain(self.assets.main_logo_raw, (168, 168))
                self.assets.boot_logo_pil = lg
                self._boot_logo_photo = ImageTk.PhotoImage(lg)
            except Exception:
                pass

        c = self.boot_canvas
        if self._boot_bg_photo is not None:
            c.create_image(cx, cy, image=self._boot_bg_photo, anchor="center")
        if self._boot_glass_photo is not None:
            c.create_image(cx, cy, image=self._boot_glass_photo, anchor="center")
        else:
            c.create_rectangle(cx - 300, cy - 222, cx + 300, cy + 222, fill="#0D111C", outline=BORDER_GLASS)

        logo_cy = cy - 72
        self._boot_logo_cy = logo_cy
        self._id_outer_ring = c.create_oval(cx - 104, logo_cy - 104, cx + 104, logo_cy + 104, outline=HOUND_CRIMSON_DIM, width=2)
        self._id_inner_ring = c.create_oval(cx - 92, logo_cy - 92, cx + 92, logo_cy + 92, fill="#0B0E17", outline=HOUND_CRIMSON, width=2)
        if self._boot_logo_photo is not None:
            c.create_image(cx, logo_cy, image=self._boot_logo_photo, anchor="center")

        c.create_text(cx, cy + 54, text="A I M H O U N D", fill=TEXT_WHITE, font=(self.ui_family, 28, "bold"))
        c.create_text(cx, cy + 84, text="3D ARENA  •  DIRECTML CV VISION  •  HOUND TUTOR", fill=RADIANT_CYAN, font=(self.mono_family, 10, "bold"))

        self._bar_w = 472
        self._bar_x1 = cx - self._bar_w // 2
        self._bar_y1 = cy + 118
        self._bar_y2 = self._bar_y1 + 10
        c.create_rectangle(self._bar_x1, self._bar_y1, self._bar_x1 + self._bar_w, self._bar_y2, fill="#161C2C", outline=BORDER_GLASS, width=1)
        self._id_bar_fill = c.create_rectangle(self._bar_x1, self._bar_y1, self._bar_x1 + 1, self._bar_y2, fill=HOUND_CRIMSON, outline="")
        self._id_bar_tip = c.create_rectangle(self._bar_x1, self._bar_y1, self._bar_x1 + 1, self._bar_y2, fill=HOUND_CRIMSON_HOVER, outline="")

        self._id_status_txt = c.create_text(
            self._bar_x1,
            self._bar_y2 + 22,
            text="INITIALIZING AIMHOUND CORE ENGINE...",
            fill=TEXT_MUTED,
            font=(self.mono_family, 10, "bold"),
            anchor="w",
        )
        self._id_pct_txt = c.create_text(
            self._bar_x1 + self._bar_w,
            self._bar_y2 + 22,
            text="000%",
            fill=HOUND_CRIMSON,
            font=(self.mono_family, 11, "bold"),
            anchor="e",
        )

        stage_labels = ["CORE", "ONNX+WARM", "TELEMETRY", "3D 144HZ", "READY"]
        self._stage_dot_ids: List[int] = []
        self._stage_lbl_ids: List[int] = []
        step_span = self._bar_w // len(stage_labels)
        for i, slbl in enumerate(stage_labels):
            sx = self._bar_x1 + i * step_span + 10
            sy = self._bar_y2 + 54
            dot = c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, fill=BORDER_DARK, outline="")
            lbl = c.create_text(sx + 10, sy, text=slbl, fill="#5D6B85", font=(self.mono_family, 9, "bold"), anchor="w")
            self._stage_dot_ids.append(dot)
            self._stage_lbl_ids.append(lbl)

        self._boot_pct = 0.0
        self._boot_start_ts = time.perf_counter()

    def _start_boot_sequence(self) -> None:
        self._boot_start_ts = time.perf_counter()

        def _preload_worker() -> None:
            # Stage 1: Cache all brand assets once
            self.assets.load_all()
            self._preload_stage = 1

            # Stage 2: Load DirectML ONNX session + run 1x3x640x640 shader warm-up pass
            self.analyzer = VodAnalyzer(run_warmup=True)
            self.dual_player = DualVodPlayer(self.analyzer.model)
            self._preload_stage = 2

            # Stage 3: Sync VOD telemetry + 3D Arena history & HOUND TUTOR
            self.tutor = HoundTutor()
            self._preload_stage = 3

            # Stage 4: Pre-build 3D Hound Arena geometry, glow sprites & procedural audio
            init_pygame_headless()
            rec_idx = self.tutor.get_recommended_drill_index() if self.tutor else 0
            self.arena_engine = HoundArenaEngine(width=980, height=620, initial_mode_idx=rec_idx)
            self.arena_engine.render()
            self._preload_stage = 4
            self._preload_done.set()

        threading.Thread(target=_preload_worker, name="AIMHOUND-BootPreload", daemon=True).start()
        self._tick_boot_animation()

    def _tick_boot_animation(self) -> None:
        elapsed = time.perf_counter() - self._boot_start_ts
        time_ratio = min(1.0, elapsed / MIN_BOOT_SECONDS)

        stage_cap = {0: 0.24, 1: 0.49, 2: 0.74, 3: 0.94, 4: 1.0}[self._preload_stage]
        target_pct = time_ratio * 100.0 if self._preload_done.is_set() else min(time_ratio * 100.0, stage_cap * 100.0)

        self._boot_pct += (target_pct - self._boot_pct) * 0.20
        if time_ratio >= 1.0 and self._preload_done.is_set() and self._boot_pct >= 99.2:
            self._boot_pct = 100.0

        pct = self._boot_pct
        is_live = bool(self.analyzer and self.analyzer.model.mode == "YOLOV11_LIVE")
        if pct < 25.0:
            status = "INITIALIZING AIMHOUND CORE ENGINE..."
            active_idx = 0
        elif pct < 50.0:
            if is_live and self.analyzer and self.analyzer.model.warmed_up:
                status = f"YOLOv11s FP16 Model Loaded ({self.analyzer.model.warmup_ms:.0f}ms GPU warm-up)"
            elif is_live:
                status = "YOLOv11s FP16 Model Loaded"
            else:
                status = "CHECKING YOLOv11s VISION MODEL..."
            active_idx = 1
        elif pct < 75.0:
            status = "SYNCING LATEST TELEMETRY & HOUND TUTOR..."
            active_idx = 2
        elif pct < 95.0:
            status = "CALIBRATING 144Hz 3D HOUND ARENA..."
            active_idx = 3
        else:
            status = "SYSTEM READY // YOLOV11_LIVE ENGINE ONLINE" if is_live else "SYSTEM READY // ENTERING AIMHOUND"
            active_idx = 4

        c = self.boot_canvas
        cx, logo_cy = self._boot_cx, self._boot_logo_cy
        pulse = 0.5 + 0.5 * math.sin(elapsed * 4.5)
        outer_r = 102 + int(pulse * 9)
        c.coords(self._id_outer_ring, cx - outer_r, logo_cy - outer_r, cx + outer_r, logo_cy + outer_r)
        c.itemconfigure(self._id_outer_ring, outline=lerp_hex("#3A0A10", HOUND_CRIMSON, 0.35 + pulse * 0.55))
        c.itemconfigure(self._id_inner_ring, outline=lerp_hex("#6E111A", HOUND_CRIMSON_HOVER, 0.50 + pulse * 0.50))

        fill_w = max(1, int(self._bar_w * (pct / 100.0)))
        x1, y1, y2 = self._bar_x1, self._bar_y1, self._bar_y2
        c.coords(self._id_bar_fill, x1, y1, x1 + fill_w, y2)
        c.coords(self._id_bar_tip, max(x1, x1 + fill_w - 16), y1, x1 + fill_w, y2)

        pct_int = int(round(pct))
        status_col = RADIANT_CYAN if (pct_int >= 95 or (active_idx == 1 and is_live)) else TEXT_MUTED
        c.itemconfigure(self._id_status_txt, text=status, fill=status_col)
        c.itemconfigure(self._id_pct_txt, text=f"{pct_int:03d}%", fill=RADIANT_CYAN if pct_int == 100 else HOUND_CRIMSON)

        for i, (dot_id, lbl_id) in enumerate(zip(self._stage_dot_ids, self._stage_lbl_ids)):
            if i < active_idx or pct_int == 100:
                c.itemconfigure(dot_id, fill=RADIANT_CYAN)
                c.itemconfigure(lbl_id, fill=RADIANT_CYAN)
            elif i == active_idx:
                c.itemconfigure(dot_id, fill=HOUND_CRIMSON)
                c.itemconfigure(lbl_id, fill=TEXT_WHITE)
            else:
                c.itemconfigure(dot_id, fill=BORDER_DARK)
                c.itemconfigure(lbl_id, fill="#5D6B85")

        if self._boot_pct >= 100.0 and elapsed >= MIN_BOOT_SECONDS and self._preload_done.is_set():
            self._finish_boot_and_build_shell()
            return

        self.after(16, self._tick_boot_animation)

    def _finish_boot_and_build_shell(self) -> None:
        self._apply_photo_icon()
        self._build_main_shell()
        self.boot_overlay.lift()
        self._animate_boot_dissolve(0)

    def _animate_boot_dissolve(self, step: int) -> None:
        total_steps = 16
        if step >= total_steps:
            self.boot_overlay.destroy()
            self.boot_finished = True
            self._schedule_glass_refresh(delay_ms=10, force=True)
            self._start_ui_pulse_loop()
            return
        t = step / total_steps
        self.boot_overlay.place(relx=0.0, rely=-(t * t * t), relwidth=1.0, relheight=1.0)
        self.after(16, self._animate_boot_dissolve, step + 1)

    # -----------------------------------------------------------------
    # MAIN GLASSMORPHIC SHELL
    # -----------------------------------------------------------------
    def _build_main_shell(self) -> None:
        self.shell = tk.Frame(self, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self.shell.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self.shell.grid_columnconfigure(0, weight=0)
        self.shell.grid_columnconfigure(1, weight=1)
        self.shell.grid_rowconfigure(0, weight=1)

        self._stage_bg_labels: List[tk.Label] = []
        self._build_sidebar()
        self._build_stage_with_background()
        self._build_home_view()
        self._build_arena_view()
        self._build_analyzer_view()
        self._build_tutor_view()

        existing = load_latest_telemetry()
        if existing:
            self._apply_telemetry_to_ui(existing)

        self._append_tutor_bubble(
            is_user=False,
            text=(
                "Hey! Drop a Valorant clip into the Dual VOD Analyzer whenever you're ready and we'll review it together—"
                "or hit one of the quick questions above if you already have a scan loaded."
            ),
            badge="READY",
        )
        self._show_tab("home", animate=False)
        self._refresh_all_glass(force=True)

    def _build_sidebar(self) -> None:
        self.sidebar = tk.Frame(self.shell, width=SIDEBAR_WIDTH, bg=BG_GUNMETAL, bd=0, highlightthickness=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        self.sidebar_bg_lbl = tk.Label(self.sidebar, bg=BG_GUNMETAL, bd=0, highlightthickness=0)
        self.sidebar_bg_lbl.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)

        brand_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand_row.pack(fill="x", padx=14, pady=(20, 14))
        if self.assets.sidebar_logo_pil is not None:
            ctk_logo = ctk.CTkImage(
                light_image=self.assets.sidebar_logo_pil,
                dark_image=self.assets.sidebar_logo_pil,
                size=(42, 42),
            )
            self._ctk_img_refs.append(ctk_logo)
            ctk.CTkLabel(brand_row, image=ctk_logo, text="", fg_color="transparent").pack(side="left", padx=(0, 10))

        word_box = ctk.CTkFrame(brand_row, fg_color="transparent")
        word_box.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(word_box, text="AIMHOUND", font=self._font(20, bold=True), text_color=TEXT_WHITE, anchor="w").pack(fill="x")
        ctk.CTkLabel(
            word_box,
            text="PRO 3D SUITE // v4.0",
            font=self._font(10, bold=True, mono=True),
            text_color=HOUND_CRIMSON,
            anchor="w",
        ).pack(fill="x")

        tk.Frame(self.sidebar, height=1, bg=BORDER_GLASS).pack(fill="x", padx=14, pady=(2, 14))

        self.nav_rows: Dict[str, Tuple[ctk.CTkFrame, ctk.CTkButton]] = {}
        for key, label in [
            ("home", "⌂   HOME COMMAND"),
            ("arena", "◎   3D HOUND ARENA"),
            ("analyzer", "▣   DUAL VOD ANALYZER"),
            ("tutor", "◈   HOUND TUTOR"),
        ]:
            wrapper = tk.Frame(self.sidebar, bg=BG_GUNMETAL, height=46, bd=0, highlightthickness=0)
            wrapper.pack(fill="x", padx=10, pady=5)
            wrapper.pack_propagate(False)
            accent = ctk.CTkFrame(wrapper, width=4, corner_radius=2, fg_color="transparent")
            accent.pack(side="left", fill="y", padx=(0, 8), pady=4)
            btn = ctk.CTkButton(
                wrapper,
                text=label,
                height=44,
                corner_radius=8,
                anchor="w",
                font=self._font(12, bold=True),
                fg_color=BG_GLASS_FALLBACK,
                hover_color=BG_HOVER,
                text_color=TEXT_WHITE,
                border_width=1,
                border_color=BORDER_GLASS,
                command=lambda k=key: self._show_tab(k),
            )
            btn.pack(side="left", fill="both", expand=True)
            self._bind_tactical_hover(btn, is_nav=True, tab_key=key)
            self.nav_rows[key] = (accent, btn)

        # Bottom Live Telemetry Capsule
        status_card = ctk.CTkFrame(
            self.sidebar,
            corner_radius=10,
            fg_color=BG_OBSIDIAN,
            border_width=1,
            border_color=BORDER_GLASS,
        )
        status_card.pack(side="bottom", fill="x", padx=12, pady=16)

        dot_row = ctk.CTkFrame(status_card, fg_color="transparent")
        dot_row.pack(fill="x", padx=12, pady=(10, 4))

        mode_str = self.analyzer.model.mode if self.analyzer else "DUMMY_DEMO"
        is_live = mode_str == "YOLOV11_LIVE"
        self.status_dot = ctk.CTkFrame(
            dot_row,
            width=10,
            height=10,
            corner_radius=5,
            fg_color=RADIANT_CYAN if is_live else SPIKE_AMBER,
        )
        self.status_dot.pack(side="left", padx=(0, 8))

        self.lbl_sidebar_mode = ctk.CTkLabel(
            dot_row,
            text=f"CV: {mode_str}",
            font=self._font(11, bold=True, mono=True),
            text_color=RADIANT_CYAN if is_live else SPIKE_AMBER,
            anchor="w",
        )
        self.lbl_sidebar_mode.pack(side="left", fill="x", expand=True)

        self.lbl_sidebar_vod = ctk.CTkLabel(
            status_card,
            text="VOD: No telemetry yet",
            font=self._font(10, mono=True),
            text_color=TEXT_MUTED,
            anchor="w",
            wraplength=198,
            justify="left",
        )
        self.lbl_sidebar_vod.pack(fill="x", padx=12, pady=2)

        has_key = self.tutor.has_api_key if self.tutor else False
        self.lbl_sidebar_ai = ctk.CTkLabel(
            status_card,
            text="TUTOR: GEMINI LIVE" if has_key else "TUTOR: OFFLINE COACH",
            font=self._font(10, bold=True, mono=True),
            text_color=RADIANT_CYAN if has_key else TEXT_MUTED,
            anchor="w",
        )
        self.lbl_sidebar_ai.pack(fill="x", padx=12, pady=(2, 10))

    def _bind_tactical_hover(
        self,
        btn: ctk.CTkButton,
        is_nav: bool = False,
        tab_key: Optional[str] = None,
        primary: bool = False,
    ) -> None:
        def _on_enter(_evt: Any) -> None:
            if is_nav and tab_key == self.current_tab:
                return
            btn.configure(border_color=HOUND_CRIMSON_HOVER if primary else HOUND_CRIMSON)

        def _on_leave(_evt: Any) -> None:
            if is_nav and tab_key == self.current_tab:
                btn.configure(border_color=HOUND_CRIMSON)
            elif primary:
                btn.configure(fg_color=HOUND_CRIMSON, border_color=HOUND_CRIMSON)
            else:
                btn.configure(border_color=BORDER_GLASS)

        def _on_press(_evt: Any) -> None:
            if primary:
                btn.configure(fg_color=HOUND_CRIMSON_PRESS)

        def _on_release(_evt: Any) -> None:
            if primary:
                btn.configure(fg_color=HOUND_CRIMSON)

        btn.bind("<Enter>", _on_enter, add="+")
        btn.bind("<Leave>", _on_leave, add="+")
        btn.bind("<ButtonPress-1>", _on_press, add="+")
        btn.bind("<ButtonRelease-1>", _on_release, add="+")

    def _build_stage_with_background(self) -> None:
        self.stage = tk.Frame(self.shell, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self.stage.grid(row=0, column=1, sticky="nsew")
        bg_lbl = tk.Label(self.stage, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        bg_lbl.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._stage_bg_labels.append(bg_lbl)
        self.views: Dict[str, tk.Frame] = {}

    def _attach_stage_bg(self, frame: tk.Frame) -> None:
        lbl = tk.Label(frame, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        lbl.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        lbl.lower()
        self._stage_bg_labels.append(lbl)

    def _on_window_configure(self, event: Any) -> None:
        if event.widget is not self or not hasattr(self, "stage"):
            return
        new_size = (event.width, event.height)
        if abs(new_size[0] - self._last_win_size[0]) < 6 and abs(new_size[1] - self._last_win_size[1]) < 6:
            return
        self._last_win_size = new_size
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self.after(80, self._apply_debounced_resize)

    def _apply_debounced_resize(self) -> None:
        self._resize_after_id = None
        self._refresh_all_glass(force=True)
        if self.current_tab == "analyzer":
            self._redraw_cached_vod_frame()

    # -----------------------------------------------------------------
    # VIEW 0: HOME COMMAND CENTER
    # -----------------------------------------------------------------
    def _build_home_view(self) -> None:
        frame = tk.Frame(self.stage, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self._attach_stage_bg(frame)
        self.views["home"] = frame

        hero = self._make_glass_card(frame, accent_hex=HOUND_CRIMSON, border_hex="#55323E", top_accent_h=3, specular_alpha=58)
        hero.pack(fill="x", padx=24, pady=(24, 18))

        ctk.CTkLabel(
            hero,
            text="COMMAND CENTER  //  AIMHOUND PRO 3D & DIRECTML SUITE",
            font=self._font(11, bold=True, mono=True),
            text_color=RADIANT_CYAN,
            fg_color="transparent",
            anchor="w",
        ).pack(fill="x", padx=24, pady=(18, 4))
        ctk.CTkLabel(
            hero,
            text="TRAIN IN TRUE 3D. INSPECT EVERY FRAME. DOMINATE DUELS.",
            font=self._font(22, bold=True),
            text_color=TEXT_WHITE,
            fg_color="transparent",
            anchor="w",
        ).pack(fill="x", padx=24, pady=(0, 6))
        ctk.CTkLabel(
            hero,
            text=(
                "Inspect Valorant clips side-by-side with live 55-class DirectML GPU overlays & instant layer toggles, "
                "get Radiant coaching from HOUND TUTOR, and train across 6 procedural 3D drills at 144 FPS."
            ),
            font=self._font(12),
            text_color=TEXT_MUTED,
            fg_color="transparent",
            anchor="w",
            justify="left",
            wraplength=850,
        ).pack(fill="x", padx=24, pady=(0, 16))

        cta_row = ctk.CTkFrame(hero, fg_color="transparent")
        cta_row.pack(fill="x", padx=24, pady=(0, 20))

        btn_enter_arena = ctk.CTkButton(
            cta_row,
            text="◎  ENTER 3D 144HZ HOUND ARENA",
            height=42,
            corner_radius=8,
            font=self._font(13, bold=True),
            fg_color=HOUND_CRIMSON,
            hover_color=HOUND_CRIMSON_HOVER,
            border_width=1,
            border_color=HOUND_CRIMSON,
            command=self._on_launch_recommended_drill,
        )
        btn_enter_arena.pack(side="left", padx=(0, 12))
        self._bind_tactical_hover(btn_enter_arena, primary=True)

        btn_open_vod = ctk.CTkButton(
            cta_row,
            text="▣  OPEN DUAL VOD ANALYZER",
            height=42,
            corner_radius=8,
            font=self._font(13, bold=True),
            fg_color=BG_ELEVATED,
            hover_color=BG_HOVER,
            border_width=1,
            border_color=BORDER_GLASS,
            text_color=TEXT_WHITE,
            command=lambda: self._show_tab("analyzer"),
        )
        btn_open_vod.pack(side="left", padx=(0, 12))
        self._bind_tactical_hover(btn_open_vod)

        ctk.CTkButton(
            cta_row,
            text="◈  OPEN HOUND TUTOR",
            height=42,
            corner_radius=8,
            font=self._font(13, bold=True),
            fg_color=RADIANT_CYAN_DARK,
            hover_color=RADIANT_CYAN_HOVER,
            border_width=1,
            border_color=RADIANT_CYAN,
            text_color=RADIANT_CYAN,
            command=lambda: self._show_tab("tutor"),
        ).pack(side="left")

        cards_row = tk.Frame(frame, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        cards_row.pack(fill="x", padx=24, pady=(0, 18))
        cards_bg = tk.Label(cards_row, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        cards_bg.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._stage_bg_labels.append(cards_bg)
        for col in range(3):
            cards_row.grid_columnconfigure(col, weight=1)

        for idx, (tag, accent_col, heading, desc, btn_txt, action) in enumerate([
            (
                "01 // 3D HOUND ARENA",
                HOUND_CRIMSON,
                "144 FPS First-Person 3D Range",
                "Vectorized NumPy 3D room, exact 0.07°/ct yaw & pitch, 6 auto-generated procedural drills ([G]).",
                "OPEN 3D ARENA →",
                lambda: self._show_tab("arena"),
            ),
            (
                "02 // DUAL VOD ANALYZER",
                RADIANT_CYAN,
                "Side-by-Side DirectML CV Player",
                "Synchronized RAW | CV viewports, clickable event timeline, 7 instant (<10ms) layer toggles.",
                "OPEN VOD PLAYER →",
                lambda: self._show_tab("analyzer"),
            ),
            (
                "03 // HOUND TUTOR",
                SPIKE_AMBER,
                "Telemetry + Arena AI Coach",
                "Syncs reports/latest_telemetry.json & reports/arena_history.json with one-click drill launches.",
                "ASK COACH →",
                lambda: self._show_tab("tutor"),
            ),
        ]):
            card = self._make_glass_card(cards_row, accent_hex=accent_col, border_hex=BORDER_GLASS, top_accent_h=3, specular_alpha=52)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 8, 0 if idx == 2 else 8))
            ctk.CTkLabel(card, text=tag, font=self._font(10, bold=True, mono=True), text_color=accent_col, fg_color="transparent", anchor="w").pack(fill="x", padx=16, pady=(16, 2))
            ctk.CTkLabel(card, text=heading, font=self._font(16, bold=True), text_color=TEXT_WHITE, fg_color="transparent", anchor="w").pack(fill="x", padx=16, pady=(0, 6))
            ctk.CTkLabel(card, text=desc, font=self._font(12), text_color=TEXT_MUTED, fg_color="transparent", anchor="w", justify="left", wraplength=260).pack(fill="x", padx=16, pady=(0, 14))
            b = ctk.CTkButton(
                card,
                text=btn_txt,
                height=34,
                corner_radius=6,
                font=self._font(12, bold=True),
                fg_color=BG_ELEVATED,
                hover_color=BG_HOVER,
                border_width=1,
                border_color=BORDER_GLASS,
                text_color=TEXT_WHITE,
                command=action,
            )
            b.pack(fill="x", padx=16, pady=(0, 16))
            self._bind_tactical_hover(b)

        home_telem = self._make_glass_card(frame, accent_hex=RADIANT_CYAN, border_hex=BORDER_GLASS, top_accent_h=2, specular_alpha=48)
        home_telem.pack(fill="x", padx=24, pady=(0, 18))
        ctk.CTkLabel(home_telem, text="LATEST VOD TELEMETRY SNAPSHOT", font=self._font(10, bold=True, mono=True), text_color=TEXT_MUTED, fg_color="transparent", anchor="w").pack(fill="x", padx=18, pady=(14, 4))
        self.lbl_home_snapshot = ctk.CTkLabel(
            home_telem,
            text="No VOD report yet — open DUAL VOD ANALYZER to scan a clip with DirectML YOLOv11s.",
            font=self._font(13, bold=True, mono=True),
            text_color=RADIANT_CYAN,
            fg_color="transparent",
            anchor="w",
        )
        self.lbl_home_snapshot.pack(fill="x", padx=18, pady=(0, 16))

    # -----------------------------------------------------------------
    # VIEW 1: MERGED 144HZ 3D FIRST-PERSON HOUND ARENA (6 PROCEDURAL DRILLS)
    # -----------------------------------------------------------------
    def _build_arena_view(self) -> None:
        frame = tk.Frame(self.stage, bg=BG_OBSIDIAN, bd=0, highlightthickness=1, highlightbackground=BORDER_GLASS)
        self.views["arena"] = frame

        # Row 1: Back, [G] Generate New Drill, Live FPS & Sens Steppers
        topbar = ctk.CTkFrame(frame, height=48, corner_radius=0, fg_color=BG_GUNMETAL)
        topbar.pack(fill="x")
        topbar.pack_propagate(False)

        self.btn_arena_back = ctk.CTkButton(
            topbar,
            text="← Back",
            width=88,
            height=30,
            corner_radius=6,
            font=self._font(12, bold=True),
            fg_color=BG_ELEVATED,
            hover_color=BG_HOVER,
            border_width=1,
            border_color=BORDER_GLASS,
            text_color=TEXT_WHITE,
            command=self._leave_arena_to_previous_tab,
        )
        self.btn_arena_back.pack(side="left", padx=(10, 8), pady=9)
        self._bind_tactical_hover(self.btn_arena_back)

        self.btn_gen_drill = ctk.CTkButton(
            topbar,
            text="⟳ GENERATE NEW DRILL [G]",
            width=210,
            height=30,
            corner_radius=6,
            font=self._font(11, bold=True, mono=True),
            fg_color=RADIANT_CYAN_DARK,
            hover_color=RADIANT_CYAN_HOVER,
            border_width=1,
            border_color=RADIANT_CYAN,
            text_color=RADIANT_CYAN,
            command=self._on_generate_new_drill,
        )
        self.btn_gen_drill.pack(side="left", padx=(0, 8), pady=9)

        btn_sens_up = ctk.CTkButton(
            topbar, text="+", width=28, height=28, corner_radius=6, font=self._font(13, bold=True, mono=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=lambda: self._step_arena_sens(0.01),
        )
        btn_sens_up.pack(side="right", padx=(2, 10), pady=10)

        btn_sens_dn = ctk.CTkButton(
            topbar, text="−", width=28, height=28, corner_radius=6, font=self._font(13, bold=True, mono=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=lambda: self._step_arena_sens(-0.01),
        )
        btn_sens_dn.pack(side="right", padx=(6, 2), pady=10)

        self.lbl_arena_sens = ctk.CTkLabel(
            topbar,
            text="144 FPS  |  SENS 0.40 (320 eDPI)",
            font=self._font(11, bold=True, mono=True),
            text_color=RADIANT_CYAN,
        )
        self.lbl_arena_sens.pack(side="right", padx=8)

        # Row 2: 6 Procedural Drill Mode Selector Pills
        mode_bar = ctk.CTkFrame(frame, height=38, corner_radius=0, fg_color="#0D111A")
        mode_bar.pack(fill="x")
        mode_bar.pack_propagate(False)

        self.arena_mode_pills: List[ctk.CTkButton] = []
        for idx, pname in enumerate(ARENA_PILL_SHORT):
            pb = ctk.CTkButton(
                mode_bar,
                text=pname,
                height=28,
                corner_radius=6,
                font=self._font(10, bold=True, mono=True),
                fg_color=BG_GLASS_FALLBACK,
                hover_color=BG_HOVER,
                border_width=1,
                border_color=BORDER_GLASS,
                text_color=TEXT_WHITE,
                command=lambda m=idx: self._set_arena_mode(m),
            )
            pb.pack(side="left", fill="x", expand=True, padx=4, pady=5)
            self._bind_tactical_hover(pb)
            self.arena_mode_pills.append(pb)

        tk.Frame(frame, height=2, bg=HOUND_CRIMSON).pack(fill="x")

        self.arena_canvas = tk.Canvas(frame, bg=BG_OBSIDIAN, bd=0, highlightthickness=0, takefocus=1)
        self.arena_canvas.pack(fill="both", expand=True)
        self._arena_canvas_item = self.arena_canvas.create_image(0, 0, anchor="nw")

        self.arena_canvas.bind("<Leave>", self._on_arena_leave)
        self.arena_canvas.bind("<Motion>", self._on_arena_motion)
        self.arena_canvas.bind("<Button-1>", self._on_arena_click)
        self.arena_canvas.bind("<Configure>", self._on_arena_resize)
        self.bind("<KeyPress>", self._on_global_key)

    def _on_generate_new_drill(self) -> None:
        if self.arena_engine is None:
            return
        self.arena_engine.generate_new_drill(start_immediately=True)
        self._lock_arena_mouse(True)
        self._update_arena_bar_ui()

    def _lock_arena_mouse(self, lock: bool) -> None:
        self._arena_mouse_locked = bool(lock)
        try:
            self.arena_canvas.configure(cursor="none" if lock else "")
        except Exception:
            pass
        if lock:
            self._warp_cursor_to_arena_center()

    def _warp_cursor_to_arena_center(self) -> None:
        try:
            cx_screen = self.arena_canvas.winfo_rootx() + self.arena_canvas.winfo_width() // 2
            cy_screen = self.arena_canvas.winfo_rooty() + self.arena_canvas.winfo_height() // 2
            self._arena_ignore_warp = True
            ctypes.windll.user32.SetCursorPos(int(cx_screen), int(cy_screen))
        except Exception:
            self._arena_ignore_warp = False

    def _step_arena_sens(self, delta: float) -> None:
        if self.arena_engine is not None:
            self.arena_engine.adjust_sensitivity(delta)
            self._update_arena_bar_ui()

    def _set_arena_mode(self, mode_idx: int) -> None:
        if self.arena_engine is None:
            self.arena_engine = HoundArenaEngine(width=980, height=620, initial_mode_idx=mode_idx)
        else:
            self.arena_engine.set_mode(mode_idx)
        self._update_arena_bar_ui()

    def _update_arena_bar_ui(self) -> None:
        if self.arena_engine is None:
            return
        cur = self.arena_engine.mode_idx
        for idx, pb in enumerate(self.arena_mode_pills):
            if idx == cur:
                pb.configure(fg_color=HOUND_CRIMSON, border_color=HOUND_CRIMSON, text_color=TEXT_WHITE)
            else:
                pb.configure(fg_color=BG_GLASS_FALLBACK, border_color=BORDER_GLASS, text_color=TEXT_MUTED)
        fps_int = int(round(self.arena_engine.measured_fps))
        self.lbl_arena_sens.configure(
            text=(
                f"{fps_int:3d} FPS  |  SENS {self.arena_engine.sensitivity:.2f} "
                f"({self.arena_engine.edpi} eDPI / {self.arena_engine.yaw_per_count:.4f}°/ct)"
            )
        )

    def _start_arena_loop(self) -> None:
        if self.arena_engine is None:
            self.arena_engine = HoundArenaEngine(width=980, height=620)
        self._update_arena_bar_ui()
        self._arena_running = True
        self._arena_last_tick = time.perf_counter()
        self._arena_fps_tick = 0
        self.arena_canvas.focus_set()
        self._tick_arena_frame()

    def _stop_arena_loop(self) -> None:
        self._arena_running = False
        self._lock_arena_mouse(False)
        if self._arena_after_id is not None:
            try:
                self.after_cancel(self._arena_after_id)
            except Exception:
                pass
            self._arena_after_id = None
        if self.arena_engine is not None and self.arena_engine.drill_active:
            self.arena_engine.stop_drill(record_summary=True)

    def _tick_arena_frame(self) -> None:
        if not self._arena_running or self.current_tab != "arena" or self.arena_engine is None:
            return

        now = time.perf_counter()
        dt = min(now - self._arena_last_tick, 0.05)
        self._arena_last_tick = now

        cw = self.arena_canvas.winfo_width()
        ch = self.arena_canvas.winfo_height()
        if cw >= 300 and ch >= 240 and (cw != self.arena_engine.width or ch != self.arena_engine.height):
            self.arena_engine.resize(cw, ch)
            self._arena_photo = None

        self.arena_engine.update(dt)
        if not self.arena_engine.drill_active and self._arena_mouse_locked:
            self._lock_arena_mouse(False)

        surf = self.arena_engine.render()
        raw_bytes = pygame.image.tobytes(surf, "RGB")
        pil_frame = Image.frombytes("RGB", (self.arena_engine.width, self.arena_engine.height), raw_bytes)

        if self._arena_photo is None:
            self._arena_photo = ImageTk.PhotoImage(pil_frame)
            self.arena_canvas.itemconfigure(self._arena_canvas_item, image=self._arena_photo)
        else:
            self._arena_photo.paste(pil_frame)

        self._arena_fps_tick += 1
        if self._arena_fps_tick % 24 == 0:
            self._update_arena_bar_ui()

        self._arena_after_id = self.after(max(1, int(round(1000.0 / ARENA_FPS))), self._tick_arena_frame)

    def _on_arena_leave(self, _evt: Any) -> None:
        if not self._arena_mouse_locked:
            self.arena_canvas.configure(cursor="")

    def _on_arena_motion(self, evt: Any) -> None:
        if not self._arena_running or self.arena_engine is None or not self.arena_engine.drill_active:
            return
        if self._arena_mouse_locked:
            cx = self.arena_canvas.winfo_width() // 2
            cy = self.arena_canvas.winfo_height() // 2
            dx = evt.x - cx
            dy = evt.y - cy
            if self._arena_ignore_warp and abs(dx) <= 2 and abs(dy) <= 2:
                self._arena_ignore_warp = False
                return
            self._arena_ignore_warp = False
            if dx != 0 or dy != 0:
                self.arena_engine.handle_relative_look(dx, dy)
                self._warp_cursor_to_arena_center()
        else:
            self.arena_engine.handle_mouse_move(evt.x, evt.y)

    def _on_arena_click(self, _evt: Any) -> None:
        if not self._arena_running or self.arena_engine is None:
            return
        self.arena_canvas.focus_set()
        if not self.arena_engine.drill_active:
            self.arena_engine.start_drill()
            self._lock_arena_mouse(True)
        else:
            self.arena_engine.handle_click()

    def _on_arena_resize(self, evt: Any) -> None:
        if self.arena_engine is not None and evt.width >= 300 and evt.height >= 240:
            self.arena_engine.resize(evt.width, evt.height)
            self._arena_photo = None

    def _leave_arena_to_previous_tab(self) -> None:
        self._stop_arena_loop()
        target = self.previous_tab if self.previous_tab != "arena" else "home"
        self._show_tab(target)

    # -----------------------------------------------------------------
    # VIEW 2: PART 5 — SIDE-BY-SIDE DUAL VOD PLAYER + TIMESCALE + 7 CV LAYERS
    # -----------------------------------------------------------------
    def _build_analyzer_view(self) -> None:
        frame = tk.Frame(self.stage, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self._attach_stage_bg(frame)
        self.views["analyzer"] = frame

        # Top Action & Model Status Glass Bar
        mode_tag = self.analyzer.model.mode if self.analyzer else "DUMMY_DEMO"
        is_live = mode_tag == "YOLOV11_LIVE"
        hdr = self._make_glass_card(
            frame,
            accent_hex=RADIANT_CYAN if is_live else SPIKE_AMBER,
            border_hex=BORDER_GLASS,
            top_accent_h=3,
            specular_alpha=52,
        )
        hdr.pack(fill="x", padx=18, pady=(14, 8))

        hrow = ctk.CTkFrame(hdr, fg_color="transparent")
        hrow.pack(fill="x", padx=14, pady=(10, 6))

        self.entry_vod_path = ctk.CTkEntry(
            hrow,
            placeholder_text="Browse a Valorant .mp4 / .webm clip to load into the Dual Player...",
            height=34,
            font=self._font(11, mono=True),
            fg_color=BG_OBSIDIAN,
            border_color=BORDER_GLASS,
            text_color=TEXT_WHITE,
        )
        self.entry_vod_path.pack(side="left", fill="x", expand=True, padx=(0, 8))

        btn_browse = ctk.CTkButton(
            hrow, text="BROWSE VOD", width=112, height=34, corner_radius=6, font=self._font(11, bold=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=self._browse_and_load_vod,
        )
        btn_browse.pack(side="left", padx=(0, 6))
        self._bind_tactical_hover(btn_browse)

        self.btn_run_analysis = ctk.CTkButton(
            hrow, text="SCAN FULL VOD", width=132, height=34, corner_radius=6, font=self._font(11, bold=True),
            fg_color=HOUND_CRIMSON, hover_color=HOUND_CRIMSON_HOVER, border_width=1, border_color=HOUND_CRIMSON,
            command=self._start_vod_analysis,
        )
        self.btn_run_analysis.pack(side="left", padx=(0, 6))
        self._bind_tactical_hover(self.btn_run_analysis, primary=True)

        btn_tutor = ctk.CTkButton(
            hrow, text="TUTOR →", width=88, height=34, corner_radius=6, font=self._font(11, bold=True),
            fg_color=RADIANT_CYAN_DARK, hover_color=RADIANT_CYAN_HOVER, border_width=1, border_color=RADIANT_CYAN,
            text_color=RADIANT_CYAN, command=lambda: self._show_tab("tutor"),
        )
        btn_tutor.pack(side="left", padx=(0, 6))

        btn_rescan = ctk.CTkButton(
            hrow, text="RESCAN", width=74, height=34, corner_radius=6, font=self._font(10, bold=True, mono=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=self._rescan_model,
        )
        btn_rescan.pack(side="left")

        # Status & Eased Scan Progress Row
        prow = ctk.CTkFrame(hdr, fg_color="transparent")
        prow.pack(fill="x", padx=14, pady=(0, 8))

        mode_note = self.analyzer.model.note if self.analyzer else "Checking ./models..."
        self.lbl_model_banner = ctk.CTkLabel(
            prow,
            text=f"{mode_tag} — {mode_note}",
            font=self._font(10, bold=True, mono=True),
            text_color=RADIANT_CYAN if is_live else SPIKE_AMBER,
            anchor="w",
        )
        self.lbl_model_banner.pack(side="left", fill="x", expand=True)

        self.lbl_progress = ctk.CTkLabel(
            prow,
            text="Ready",
            font=self._font(10, mono=True),
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self.lbl_progress.pack(side="right", padx=(8, 0))

        self.progress_bar = ctk.CTkProgressBar(hdr, height=6, corner_radius=3, fg_color=BG_OBSIDIAN, progress_color=RADIANT_CYAN)
        self.progress_bar.set(0.0)
        self.progress_bar.pack(fill="x", padx=14, pady=(0, 8))

        # SIDE-BY-SIDE SYNCHRONIZED DUAL VIEWPORTS
        vp_row = tk.Frame(frame, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        vp_row.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        vp_bg = tk.Label(vp_row, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        vp_bg.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._stage_bg_labels.append(vp_bg)
        vp_row.grid_columnconfigure(0, weight=1)
        vp_row.grid_columnconfigure(1, weight=1)
        vp_row.grid_rowconfigure(0, weight=1)

        # Left Panel: RAW GAMEPLAY
        left_card = self._make_glass_card(vp_row, accent_hex=BORDER_GLASS, border_hex=BORDER_GLASS, top_accent_h=2, specular_alpha=40)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        ctk.CTkLabel(
            left_card, text="RAW GAMEPLAY", font=self._font(11, bold=True, mono=True),
            text_color=TEXT_WHITE, fg_color="transparent", anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 4))
        self.canvas_vod_left = tk.Canvas(left_card, bg=BG_OBSIDIAN, bd=0, highlightthickness=1, highlightbackground=BORDER_DARK)
        self.canvas_vod_left.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._vod_left_item = self.canvas_vod_left.create_image(0, 0, anchor="nw")
        self.canvas_vod_left.create_text(
            220, 130, text="Load a .mp4 / .webm clip to preview RAW video", fill=TEXT_MUTED, font=(self.mono_family, 10), tags="placeholder"
        )

        # Right Panel: AIMHOUND CV VISION
        right_card = self._make_glass_card(vp_row, accent_hex=RADIANT_CYAN, border_hex=BORDER_GLASS, top_accent_h=2, specular_alpha=46)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        rh = ctk.CTkFrame(right_card, fg_color="transparent")
        rh.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(
            rh, text="AIMHOUND CV VISION (YOLOv11s DirectML)", font=self._font(11, bold=True, mono=True),
            text_color=RADIANT_CYAN, anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self.lbl_layer_ms = ctk.CTkLabel(rh, text="overlay: --ms", font=self._font(10, mono=True), text_color=TEXT_MUTED)
        self.lbl_layer_ms.pack(side="right")

        self.canvas_vod_right = tk.Canvas(right_card, bg=BG_OBSIDIAN, bd=0, highlightthickness=1, highlightbackground=BORDER_DARK)
        self.canvas_vod_right.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._vod_right_item = self.canvas_vod_right.create_image(0, 0, anchor="nw")
        self.canvas_vod_right.create_text(
            220, 130, text="Synchronized 55-class CV overlays appear here", fill=TEXT_MUTED, font=(self.mono_family, 10), tags="placeholder"
        )

        # 7 FLEXIBLE LIVE CV LAYER TOGGLES (INSTANT <10ms REDRAW)
        layer_card = self._make_glass_card(frame, border_hex=BORDER_GLASS, specular_alpha=36)
        layer_card.pack(fill="x", padx=18, pady=(0, 8))

        lrow = ctk.CTkFrame(layer_card, fg_color="transparent")
        lrow.pack(fill="x", padx=10, pady=6)
        self.layer_vars: Dict[str, ctk.BooleanVar] = {}
        for key, label, col in CV_LAYER_DEFS:
            var = ctk.BooleanVar(value=True)
            self.layer_vars[key] = var
            cb = ctk.CTkCheckBox(
                lrow,
                text=label,
                variable=var,
                font=self._font(10, bold=True, mono=True),
                text_color=col,
                fg_color=HOUND_CRIMSON,
                hover_color=HOUND_CRIMSON_HOVER,
                border_color=BORDER_GLASS,
                checkbox_width=16,
                checkbox_height=16,
                command=lambda k=key: self._on_toggle_cv_layer(k),
            )
            cb.pack(side="left", padx=6, pady=2)

        # INTERACTIVE TIMESCALE SCRUBBER WITH COLORED CLICKABLE EVENT MARKERS
        tl_card = self._make_glass_card(frame, accent_hex=HOUND_CRIMSON, border_hex=BORDER_GLASS, top_accent_h=2, specular_alpha=42)
        tl_card.pack(fill="x", padx=18, pady=(0, 8))

        self.timeline_canvas = tk.Canvas(tl_card, height=34, bg="#0C101A", bd=0, highlightthickness=0, cursor="hand2")
        self.timeline_canvas.pack(fill="x", padx=12, pady=(8, 4))
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_click)
        self.timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)
        self.timeline_canvas.bind("<Configure>", lambda _e: self._draw_timeline())

        ctrl_row = ctk.CTkFrame(tl_card, fg_color="transparent")
        ctrl_row.pack(fill="x", padx=12, pady=(0, 8))

        self.btn_play_pause = ctk.CTkButton(
            ctrl_row, text="▶ PLAY [SPACE]", width=124, height=30, corner_radius=6, font=self._font(11, bold=True, mono=True),
            fg_color=HOUND_CRIMSON, hover_color=HOUND_CRIMSON_HOVER, command=self._on_toggle_vod_play,
        )
        self.btn_play_pause.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            ctrl_row, text="◀ -1F", width=62, height=30, corner_radius=6, font=self._font(11, bold=True, mono=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=lambda: self._on_step_vod(-1),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            ctrl_row, text="+1F ▶", width=62, height=30, corner_radius=6, font=self._font(11, bold=True, mono=True),
            fg_color=BG_ELEVATED, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
            command=lambda: self._on_step_vod(1),
        ).pack(side="left", padx=(3, 12))

        self.lbl_vod_time = ctk.CTkLabel(
            ctrl_row,
            text="00:00.00 / 00:00.00   |   FRAME 00000",
            font=self._font(11, bold=True, mono=True),
            text_color=RADIANT_CYAN,
        )
        self.lbl_vod_time.pack(side="left", padx=6)

        # Speed Selector Pills (0.25x, 0.5x, 1.0x)
        self.speed_btns: Dict[float, ctk.CTkButton] = {}
        for spd, slbl in [(1.0, "1.0×"), (0.5, "0.5×"), (0.25, "0.25×")]:
            sb = ctk.CTkButton(
                ctrl_row, text=slbl, width=54, height=28, corner_radius=6, font=self._font(10, bold=True, mono=True),
                fg_color=HOUND_CRIMSON if spd == 1.0 else BG_ELEVATED, hover_color=BG_HOVER,
                border_width=1, border_color=HOUND_CRIMSON if spd == 1.0 else BORDER_GLASS,
                command=lambda s=spd: self._on_set_vod_speed(s),
            )
            sb.pack(side="right", padx=3)
            self.speed_btns[spd] = sb

        ctk.CTkLabel(
            ctrl_row,
            text="● Head  ▲ Overshoot  ◆ Smoke  ⚡ Flash",
            font=self._font(10, mono=True),
            text_color=TEXT_MUTED,
        ).pack(side="right", padx=(6, 12))

        # COMPACT TELEMETRY KPI STRIP
        kpi_bar = self._make_glass_card(frame, border_hex=BORDER_GLASS, specular_alpha=36)
        kpi_bar.pack(fill="x", padx=18, pady=(0, 14))
        krow = ctk.CTkFrame(kpi_bar, fg_color="transparent")
        krow.pack(fill="x", padx=12, pady=8)

        self.kpi_labels: Dict[str, ctk.CTkLabel] = {}
        for key, label, default_val, col in [
            ("avg_ttd_ms", "TTD", "-- ms", RADIANT_CYAN),
            ("pre_aim_dy_px", "Δy", "-- px", SPIKE_AMBER),
            ("overshoot_rate_pct", "OVERSHOOT", "-- %", HOUND_CRIMSON),
            ("dominant_weak_side", "WEAK", "--", TEXT_WHITE),
        ]:
            box = ctk.CTkFrame(krow, fg_color=BG_OBSIDIAN, corner_radius=6, border_width=1, border_color=BORDER_DARK)
            box.pack(side="left", padx=(0, 8))
            ctk.CTkLabel(box, text=f"{label}: ", font=self._font(10, bold=True, mono=True), text_color=TEXT_MUTED).pack(side="left", padx=(10, 0), pady=4)
            vl = ctk.CTkLabel(box, text=default_val, font=self._font(11, bold=True, mono=True), text_color=col)
            vl.pack(side="left", padx=(0, 10), pady=4)
            self.kpi_labels[key] = vl

        self.lbl_rec_drill = ctk.CTkLabel(
            krow, text="DRILL: --", font=self._font(11, bold=True, mono=True), text_color=RADIANT_CYAN, anchor="w"
        )
        self.lbl_rec_drill.pack(side="left", fill="x", expand=True, padx=8)

        btn_drill = ctk.CTkButton(
            krow, text="◎ LAUNCH RECOMMENDED DRILL", height=30, corner_radius=6, font=self._font(11, bold=True),
            fg_color=HOUND_CRIMSON, hover_color=HOUND_CRIMSON_HOVER, command=self._on_launch_recommended_drill,
        )
        btn_drill.pack(side="right")

    # -----------------------------------------------------------------
    # DUAL VOD PLAYER INTERACTIONS & <10ms LAYER TOGGLES
    # -----------------------------------------------------------------
    def _browse_and_load_vod(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Valorant Gameplay Clip",
            filetypes=[("Video Files", "*.mp4 *.webm *.mkv *.avi *.mov"), ("All Files", "*.*")],
        )
        if not selected:
            return
        self.entry_vod_path.delete(0, "end")
        self.entry_vod_path.insert(0, selected)
        self._load_video_into_dual_player(Path(selected))

    def _load_video_into_dual_player(self, vpath: Path) -> None:
        if self.dual_player is None:
            return
        try:
            self._vod_buf_pool.clear()
            meta = self.dual_player.open_video(vpath)
            self.canvas_vod_left.delete("placeholder")
            self.canvas_vod_right.delete("placeholder")
            self._vod_left_photo = None
            self._vod_right_photo = None
            self.btn_play_pause.configure(text="▶ PLAY [SPACE]")
            self.lbl_progress.configure(
                text=f"Loaded {vpath.name} ({meta['resolution']} @ {meta['fps']} FPS)",
                text_color=RADIANT_CYAN,
            )
            self._draw_timeline()
            self._start_vod_poll_loop()
        except Exception as exc:
            messagebox.showerror("Video Load Error", str(exc))

    def _start_vod_poll_loop(self) -> None:
        if self._vod_poll_after_id is not None:
            return
        self._poll_vod_ring_buffer()

    def _stop_vod_poll_loop(self) -> None:
        if self._vod_poll_after_id is not None:
            try:
                self.after_cancel(self._vod_poll_after_id)
            except Exception:
                pass
            self._vod_poll_after_id = None

    def _poll_vod_ring_buffer(self) -> None:
        self._vod_poll_after_id = None
        if self.current_tab != "analyzer" or self.dual_player is None:
            return
        item = self.dual_player.pop_latest_frame()
        if item is not None:
            fidx, raw_bgr, dets = item
            self._paint_dual_viewports(fidx, raw_bgr, dets)
        self._vod_poll_after_id = self.after(16, self._poll_vod_ring_buffer)

    def _paint_dual_viewports(
        self,
        frame_idx: int,
        raw_bgr: np.ndarray,
        dets: List[Any],
        right_only: bool = False,
    ) -> None:
        if self.analyzer is None or self.dual_player is None:
            return
        t0 = time.perf_counter()
        vw = max(240, self.canvas_vod_left.winfo_width())
        vh = max(140, self.canvas_vod_left.winfo_height())
        if (vw, vh) != self._vod_vp_size:
            self._vod_vp_size = (vw, vh)
            self._vod_left_photo = None
            self._vod_right_photo = None
            right_only = False

        left_rgb, right_rgb = render_cv_overlay(
            raw_bgr=raw_bgr,
            detections=dets,
            class_names=self.analyzer.model.class_names,
            layers=self._vod_layers,
            viewport_size=(vw, vh),
            buf_pool=self._vod_buf_pool,
            right_only=right_only,
        )

        if not right_only or self._vod_left_photo is None:
            left_pil = Image.fromarray(left_rgb)
            if self._vod_left_photo is None:
                self._vod_left_photo = ImageTk.PhotoImage(left_pil)
                self.canvas_vod_left.itemconfigure(self._vod_left_item, image=self._vod_left_photo)
            else:
                self._vod_left_photo.paste(left_pil)

        right_pil = Image.fromarray(right_rgb)
        if self._vod_right_photo is None:
            self._vod_right_photo = ImageTk.PhotoImage(right_pil)
            self.canvas_vod_right.itemconfigure(self._vod_right_item, image=self._vod_right_photo)
        else:
            self._vod_right_photo.paste(right_pil)

        self._last_toggle_ms = (time.perf_counter() - t0) * 1000.0
        self.lbl_layer_ms.configure(text=f"overlay: {self._last_toggle_ms:.1f}ms | {len(dets)} dets")

        if not right_only:
            cur_t = frame_idx / max(1.0, self.dual_player.fps)
            self.lbl_vod_time.configure(
                text=f"{format_timestamp(cur_t)} / {format_timestamp(self.dual_player.duration_sec)}   |   FRAME {frame_idx:05d}"
            )
            self._draw_timeline()

    def _redraw_cached_vod_frame(self) -> None:
        """Instant <10ms redraw on layer toggle using cached raw frame + detections (NO ONNX!)."""
        if self.dual_player is None:
            return
        cached = self.dual_player.get_cached_current_frame()
        if cached is not None:
            fidx, raw_bgr, dets = cached
            self._paint_dual_viewports(fidx, raw_bgr, dets, right_only=True)

    def _on_toggle_cv_layer(self, key: str) -> None:
        self._vod_layers[key] = bool(self.layer_vars[key].get())
        self._redraw_cached_vod_frame()

    def _on_toggle_vod_play(self) -> None:
        if self.dual_player is None or self.dual_player.frame_count <= 0:
            return
        playing = self.dual_player.toggle_play()
        self.btn_play_pause.configure(text="⏸ PAUSE [SPACE]" if playing else "▶ PLAY [SPACE]")
        self._start_vod_poll_loop()

    def _on_step_vod(self, delta: int) -> None:
        if self.dual_player is None or self.dual_player.frame_count <= 0:
            return
        self.dual_player.step(delta)
        self.btn_play_pause.configure(text="▶ PLAY [SPACE]")
        self._start_vod_poll_loop()

    def _on_set_vod_speed(self, spd: float) -> None:
        if self.dual_player is not None:
            self.dual_player.set_speed(spd)
        for val, btn in self.speed_btns.items():
            active = abs(val - spd) < 0.01
            btn.configure(
                fg_color=HOUND_CRIMSON if active else BG_ELEVATED,
                border_color=HOUND_CRIMSON if active else BORDER_GLASS,
            )

    def _draw_timeline(self) -> None:
        c = self.timeline_canvas
        w = max(200, c.winfo_width())
        h = max(28, c.winfo_height())
        c.delete("all")

        pad = 14
        track_y = h // 2 + 2
        track_w = max(10, w - pad * 2)
        c.create_rectangle(pad, track_y - 3, pad + track_w, track_y + 3, fill="#1B2234", outline=BORDER_GLASS)

        total = self.dual_player.frame_count if self.dual_player else 0
        cur = self.dual_player.current_frame_idx if self.dual_player else 0
        ratio = (cur / max(1, total - 1)) if total > 1 else 0.0
        playhead_x = pad + ratio * track_w

        c.create_rectangle(pad, track_y - 3, playhead_x, track_y + 3, fill=HOUND_CRIMSON, outline="")

        # Draw clickable colored event markers on the timeline
        self._vod_marker_hitboxes.clear()
        markers = self.dual_player.timeline_markers if self.dual_player else []
        if total > 1 and markers:
            for mk in markers:
                mf = int(mk.get("frame_idx", 0))
                mx = pad + (mf / max(1, total - 1)) * track_w
                kind = mk.get("kind", "head")
                my = track_y - 8
                if kind == "head":
                    c.create_oval(mx - 4, my - 4, mx + 4, my + 4, fill=RADIANT_CYAN, outline=BG_OBSIDIAN)
                elif kind == "overshoot":
                    c.create_polygon(mx, my - 5, mx - 5, my + 4, mx + 5, my + 4, fill=HOUND_CRIMSON, outline=BG_OBSIDIAN)
                elif kind == "smoke":
                    c.create_polygon(mx, my - 5, mx + 5, my, mx, my + 5, mx - 5, my, fill=SMOKE_PURPLE, outline=BG_OBSIDIAN)
                elif kind == "flash":
                    c.create_polygon(mx + 1, my - 6, mx - 4, my, mx, my, mx - 2, my + 6, mx + 4, my - 1, mx, my - 1, fill=SPIKE_AMBER, outline="")
                self._vod_marker_hitboxes.append((mx - 7, mx + 7, mf))

        # Playhead knob
        c.create_oval(playhead_x - 6, track_y - 6, playhead_x + 6, track_y + 6, fill=TEXT_WHITE, outline=HOUND_CRIMSON, width=2)

    def _on_timeline_click(self, evt: Any) -> None:
        if self.dual_player is None or self.dual_player.frame_count <= 1:
            return
        # Check clickable event markers first!
        for x1, x2, mf in self._vod_marker_hitboxes:
            if x1 <= evt.x <= x2:
                self.dual_player.seek(mf)
                self._start_vod_poll_loop()
                return
        self._seek_timeline_x(evt.x)

    def _on_timeline_drag(self, evt: Any) -> None:
        self._seek_timeline_x(evt.x)

    def _seek_timeline_x(self, x: float) -> None:
        if self.dual_player is None or self.dual_player.frame_count <= 1:
            return
        w = max(200, self.timeline_canvas.winfo_width())
        pad = 14
        ratio = max(0.0, min(1.0, (x - pad) / max(1.0, w - pad * 2)))
        target_frame = int(round(ratio * (self.dual_player.frame_count - 1)))
        self.dual_player.seek(target_frame)
        self._start_vod_poll_loop()

    # -----------------------------------------------------------------
    # VIEW 3: HOUND TUTOR AI COACH
    # -----------------------------------------------------------------
    def _build_tutor_view(self) -> None:
        frame = tk.Frame(self.stage, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        self._attach_stage_bg(frame)
        self.views["tutor"] = frame

        header = self._make_glass_card(frame, accent_hex=HOUND_CRIMSON, border_hex="#55323E", top_accent_h=3, specular_alpha=58)
        header.pack(fill="x", padx=22, pady=(20, 10))
        h_body = ctk.CTkFrame(header, fg_color="transparent")
        h_body.pack(fill="x", padx=16, pady=(14, 12))

        self.tutor_avatar_ring = ctk.CTkFrame(
            h_body, width=70, height=70, corner_radius=35, fg_color=BG_OBSIDIAN, border_width=2, border_color=HOUND_CRIMSON
        )
        self.tutor_avatar_ring.pack(side="left", padx=(0, 14))
        self.tutor_avatar_ring.pack_propagate(False)
        if self.assets.tutor_hero_pil is not None:
            hero_img = ctk.CTkImage(light_image=self.assets.tutor_hero_pil, dark_image=self.assets.tutor_hero_pil, size=(62, 62))
            self._ctk_img_refs.append(hero_img)
            ctk.CTkLabel(self.tutor_avatar_ring, image=hero_img, text="").pack(expand=True)
        else:
            ctk.CTkLabel(self.tutor_avatar_ring, text="HT", font=self._font(20, bold=True), text_color=HOUND_CRIMSON).pack(expand=True)

        title_col = ctk.CTkFrame(h_body, fg_color="transparent")
        title_col.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(title_col, text="HOUND TUTOR  //  RADIANT AI MECHANICS COACH", font=self._font(18, bold=True), text_color=TEXT_WHITE, anchor="w").pack(fill="x")
        backend_txt = self.tutor.backend_label if self.tutor else "OFFLINE COACH"
        has_key = self.tutor.has_api_key if self.tutor else False
        self.lbl_tutor_backend = ctk.CTkLabel(title_col, text=f"ENGINE: {backend_txt}", font=self._font(10, bold=True, mono=True), text_color=RADIANT_CYAN if has_key else SPIKE_AMBER, anchor="w")
        self.lbl_tutor_backend.pack(fill="x")
        self.lbl_tutor_telemetry = ctk.CTkLabel(title_col, text="TELEMETRY: No latest_telemetry.json loaded yet.", font=self._font(11, mono=True), text_color=TEXT_MUTED, anchor="w")
        self.lbl_tutor_telemetry.pack(fill="x", pady=(2, 0))

        self.btn_tutor_launch_drill = ctk.CTkButton(
            h_body, text="[Launch Recommended Drill]", height=42, corner_radius=8, font=self._font(12, bold=True),
            fg_color=HOUND_CRIMSON, hover_color=HOUND_CRIMSON_HOVER, border_width=1, border_color=HOUND_CRIMSON,
            command=self._on_launch_recommended_drill,
        )
        self.btn_tutor_launch_drill.pack(side="right", padx=(10, 0))
        self._bind_tactical_hover(self.btn_tutor_launch_drill, primary=True)

        qp_grid = tk.Frame(frame, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        qp_grid.pack(fill="x", padx=22, pady=(0, 10))
        qp_bg = tk.Label(qp_grid, bg=BG_OBSIDIAN, bd=0, highlightthickness=0)
        qp_bg.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._stage_bg_labels.append(qp_bg)
        qp_grid.grid_columnconfigure(0, weight=1)
        qp_grid.grid_columnconfigure(1, weight=1)

        for idx, qtext in enumerate(QUICK_PROMPTS):
            r, c = divmod(idx, 2)
            pill = ctk.CTkButton(
                qp_grid, text=f"⚡  {qtext}", height=34, corner_radius=17, font=self._font(11, bold=True),
                fg_color=BG_GLASS_FALLBACK, hover_color=BG_HOVER, border_width=1, border_color=BORDER_GLASS,
                text_color=TEXT_WHITE, anchor="w", command=lambda p=qtext: self._send_tutor_message(p),
            )
            pill.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 5, 5 if c == 0 else 0), pady=3)
            self._bind_tactical_hover(pill)

        chat_glass = self._make_glass_card(frame, border_hex=BORDER_GLASS, specular_alpha=42)
        chat_glass.pack(fill="both", expand=True, padx=22, pady=(0, 10))
        self.chat_scroll = ctk.CTkScrollableFrame(chat_glass, fg_color=BG_OBSIDIAN, border_width=0, corner_radius=8)
        self.chat_scroll.pack(fill="both", expand=True, padx=10, pady=10)

        self._bubble_avatar_ctk: Optional[ctk.CTkImage] = None
        if self.assets.tutor_bubble_pil is not None:
            self._bubble_avatar_ctk = ctk.CTkImage(light_image=self.assets.tutor_bubble_pil, dark_image=self.assets.tutor_bubble_pil, size=(30, 30))
            self._ctk_img_refs.append(self._bubble_avatar_ctk)

        in_row = self._make_glass_card(frame, border_hex=BORDER_GLASS, specular_alpha=38)
        in_row.pack(fill="x", padx=22, pady=(0, 18))
        in_inner = ctk.CTkFrame(in_row, fg_color="transparent")
        in_inner.pack(fill="x", padx=10, pady=8)

        self.entry_chat = ctk.CTkEntry(
            in_inner,
            placeholder_text="Ask HOUND TUTOR about your VOD detections, Δy, sensitivity, or 3D Arena runs...",
            height=42, corner_radius=8, font=self._font(12), fg_color=BG_OBSIDIAN, border_color=BORDER_GLASS, text_color=TEXT_WHITE,
        )
        self.entry_chat.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.entry_chat.bind("<Return>", lambda _evt: self._send_tutor_message())

        self.btn_send_chat = ctk.CTkButton(
            in_inner, text="SEND  ➤", width=120, height=42, corner_radius=8, font=self._font(13, bold=True),
            fg_color=HOUND_CRIMSON, hover_color=HOUND_CRIMSON_HOVER, border_width=1, border_color=HOUND_CRIMSON,
            command=self._send_tutor_message,
        )
        self.btn_send_chat.pack(side="right")
        self._bind_tactical_hover(self.btn_send_chat, primary=True)

    def _append_tutor_bubble(self, is_user: bool, text: str, badge: str = "") -> ctk.CTkFrame:
        ts = datetime.now().strftime("%H:%M")
        row = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        row.pack(fill="x", padx=6, pady=6)
        if is_user:
            bubble = ctk.CTkFrame(row, fg_color="#281219", border_width=1, border_color=HOUND_CRIMSON_DIM, corner_radius=12)
            bubble.pack(side="right", anchor="e", padx=(90, 4))
            ctk.CTkLabel(bubble, text=f"YOU  •  {ts}", font=self._font(10, bold=True, mono=True), text_color=HOUND_CRIMSON_HOVER, anchor="e").pack(fill="x", padx=14, pady=(8, 2))
            ctk.CTkLabel(bubble, text=text.strip(), font=self._font(12), text_color=TEXT_WHITE, justify="left", anchor="w", wraplength=560).pack(fill="x", padx=14, pady=(0, 10))
        else:
            if self._bubble_avatar_ctk is not None:
                ctk.CTkLabel(row, image=self._bubble_avatar_ctk, text="").pack(side="left", anchor="n", padx=(2, 8), pady=4)
            bubble = ctk.CTkFrame(row, fg_color="#151C2C", border_width=1, border_color=BORDER_GLASS, corner_radius=12)
            bubble.pack(side="left", anchor="w", padx=(0, 60))
            hdr_lbl = f"HOUND TUTOR  //  {badge}  •  {ts}" if badge else f"HOUND TUTOR  •  {ts}"
            ctk.CTkLabel(bubble, text=hdr_lbl, font=self._font(10, bold=True, mono=True), text_color=RADIANT_CYAN, anchor="w").pack(fill="x", padx=14, pady=(8, 3))
            ctk.CTkLabel(
                bubble,
                text=text.strip(),
                font=self._font(12),
                text_color=TEXT_WHITE,
                justify="left",
                anchor="w",
                wraplength=650,
            ).pack(fill="x", padx=14, pady=(0, 10))
        self.after(20, self._scroll_chat_to_bottom)
        return row

    def _scroll_chat_to_bottom(self) -> None:
        try:
            self.chat_scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    # -----------------------------------------------------------------
    # GLOBAL KEYBOARD SHORTCUTS (3D ARENA + DUAL VOD PLAYER)
    # -----------------------------------------------------------------
    def _on_global_key(self, evt: Any) -> None:
        ks = (evt.keysym or "").lower()
        # Ignore shortcuts while typing in text entry boxes
        focused = self.focus_get()
        if isinstance(focused, (tk.Entry, tk.Text)):
            return

        if self.current_tab == "arena" and self._arena_running and self.arena_engine is not None:
            if ks == "escape":
                if self.arena_engine.drill_active:
                    self.arena_engine.stop_drill(record_summary=True)
                    self._lock_arena_mouse(False)
                else:
                    self._leave_arena_to_previous_tab()
            elif ks == "space":
                if self.arena_engine.drill_active:
                    self.arena_engine.stop_drill(record_summary=True)
                    self._lock_arena_mouse(False)
                else:
                    self.arena_engine.start_drill()
                    self._lock_arena_mouse(True)
            elif ks == "g":
                self._on_generate_new_drill()
            elif ks in ("1", "2", "3", "4", "5", "6"):
                self._set_arena_mode(int(ks) - 1)
            elif ks == "up":
                self._step_arena_sens(0.01)
            elif ks == "down":
                self._step_arena_sens(-0.01)
            return

        if self.current_tab == "analyzer":
            if ks == "space":
                self._on_toggle_vod_play()
            elif ks == "left":
                self._on_step_vod(-1)
            elif ks == "right":
                self._on_step_vod(1)

    # -----------------------------------------------------------------
    # TAB SWITCHING & ANIMATIONS
    # -----------------------------------------------------------------
    def _show_tab(self, tab_key: str, animate: bool = True) -> None:
        if tab_key not in self.views:
            return
        prev = self.current_tab
        if tab_key == "arena" and prev != "arena":
            self.previous_tab = prev
        if prev == "arena" and tab_key != "arena":
            self._stop_arena_loop()
        if prev == "analyzer" and tab_key != "analyzer":
            if self.dual_player:
                self.dual_player.set_playing(False)
            self._stop_vod_poll_loop()

        self.current_tab = tab_key
        for key, (accent, btn) in self.nav_rows.items():
            if key == tab_key:
                accent.configure(fg_color=HOUND_CRIMSON)
                btn.configure(fg_color=BG_ELEVATED, border_color=HOUND_CRIMSON, text_color=TEXT_WHITE)
            else:
                accent.configure(fg_color="transparent")
                btn.configure(fg_color=BG_GLASS_FALLBACK, border_color=BORDER_GLASS, text_color=TEXT_MUTED)

        for key, frame in self.views.items():
            if key != tab_key:
                frame.place_forget()

        active_frame = self.views[tab_key]
        if tab_key == "arena":
            active_frame.place(relx=0.010, rely=0.012, relwidth=0.980, relheight=0.976)
            self._start_arena_loop()
            return

        if animate:
            self._animate_tab_slide(active_frame, step=0)
        else:
            active_frame.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
            self._schedule_glass_refresh(delay_ms=15, force=False)

        if tab_key == "analyzer":
            self._start_vod_poll_loop()
            self.after(60, self._draw_timeline)
        elif tab_key == "tutor":
            self._refresh_tutor_banner()

    def _animate_tab_slide(self, frame: tk.Frame, step: int) -> None:
        total = 7
        t = min(1.0, step / total)
        ease = 1.0 - (1.0 - t) ** 3
        frame.place(relx=(1.0 - ease) * 0.025, rely=0.0, relwidth=1.0, relheight=1.0)
        if step < total:
            self.after(16, self._animate_tab_slide, frame, step + 1)
        else:
            self._schedule_glass_refresh(delay_ms=10, force=False)

    def _start_ui_pulse_loop(self) -> None:
        self._tick_ui_pulse()

    def _tick_ui_pulse(self) -> None:
        if self.current_tab == "arena":
            self.after(140, self._tick_ui_pulse)
            return

        self._pulse_phase += 0.09
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        is_live = bool(self.analyzer and self.analyzer.model.mode == "YOLOV11_LIVE")
        dot_col = lerp_hex("#065F52", RADIANT_CYAN, 0.35 + pulse * 0.65) if is_live else lerp_hex("#7A5400", SPIKE_AMBER, 0.35 + pulse * 0.65)
        try:
            self.status_dot.configure(fg_color=dot_col)
            if self.current_tab == "tutor":
                self.tutor_avatar_ring.configure(border_color=lerp_hex("#6E0F14", HOUND_CRIMSON_HOVER, 0.35 + pulse * 0.65))
        except Exception:
            pass

        if abs(self._progress_target - self._progress_display) > 0.002:
            self._progress_display += (self._progress_target - self._progress_display) * 0.24
            try:
                self.progress_bar.set(max(0.0, min(1.0, self._progress_display)))
            except Exception:
                pass

        if self._tutor_busy and self._typing_dots_lbl is not None:
            self._typing_step += 1
            if self._typing_step % 7 == 0:
                frames = [
                    "Hound Tutor is typing.",
                    "Hound Tutor is typing..",
                    "Hound Tutor is typing...",
                ]
                try:
                    self._typing_dots_lbl.configure(text=frames[(self._typing_step // 7) % 3])
                except Exception:
                    pass

        self.after(33, self._tick_ui_pulse)

    # -----------------------------------------------------------------
    # ACTIONS: RECOMMENDED DRILL, FULL VOD SCAN, HOUND TUTOR
    # -----------------------------------------------------------------
    def _on_launch_recommended_drill(self) -> None:
        rec_idx = self.tutor.get_recommended_drill_index() if self.tutor else 0
        self._set_arena_mode(rec_idx)
        self._show_tab("arena")

    def _rescan_model(self) -> None:
        if self.analyzer is None:
            return
        handle = self.analyzer.refresh_model(run_warmup=True)
        if self.dual_player is not None:
            self.dual_player.model = handle
        col = RADIANT_CYAN if handle.mode == "YOLOV11_LIVE" else SPIKE_AMBER
        self.lbl_model_banner.configure(text=f"{handle.mode} — {handle.note}", text_color=col)
        self.lbl_sidebar_mode.configure(text=f"CV: {handle.mode}", text_color=col)

    def _start_vod_analysis(self) -> None:
        if self.analyzer is None or (self._analysis_thread and self._analysis_thread.is_alive()):
            return
        raw_path = self.entry_vod_path.get().strip()
        if not raw_path:
            self._browse_and_load_vod()
            raw_path = self.entry_vod_path.get().strip()
            if not raw_path:
                return
        vpath = Path(raw_path)
        if not vpath.is_file():
            messagebox.showwarning("File Not Found", f"Could not find video file:\n{vpath}")
            return

        if self.dual_player and self.dual_player.video_path != vpath:
            self._load_video_into_dual_player(vpath)

        self._cancel_event.clear()
        self._progress_display = 0.0
        self._progress_target = 0.04
        self.progress_bar.set(0.0)
        self.btn_run_analysis.configure(state="disabled", text="SCANNING...")
        self.lbl_progress.configure(text=f"Scanning {vpath.name}...", text_color=RADIANT_CYAN)

        def _worker() -> None:
            try:
                assert self.analyzer is not None
                telemetry = self.analyzer.analyze_video(
                    vpath,
                    progress_cb=lambda pct, msg: self.after(0, self._on_analysis_progress, pct, msg),
                    cancel_event=self._cancel_event,
                    base_stride=3,
                )
                self.after(0, self._on_analysis_complete, telemetry)
            except Exception as exc:
                self.after(0, self._on_analysis_error, str(exc))

        self._analysis_thread = threading.Thread(target=_worker, name="AIMHOUND-VodScan", daemon=True)
        self._analysis_thread.start()

    def _on_analysis_progress(self, pct: float, msg: str) -> None:
        self._progress_target = max(0.0, min(1.0, pct / 100.0))
        self.lbl_progress.configure(text=f"[{pct:5.1f}%] {msg}", text_color=RADIANT_CYAN)

    def _on_analysis_complete(self, telemetry: Dict[str, Any]) -> None:
        self.btn_run_analysis.configure(state="normal", text="SCAN FULL VOD")
        self._progress_target = 1.0
        self._progress_display = 1.0
        self.progress_bar.set(1.0)

        if self.analyzer and self.dual_player:
            self.dual_player.attach_scan_cache(
                self.analyzer.last_detections_cache,
                self.analyzer.last_timeline_markers,
            )
            self._draw_timeline()
            self._redraw_cached_vod_frame()

        self._apply_telemetry_to_ui(telemetry)
        if self.tutor:
            self.tutor.set_telemetry(telemetry)
        self._refresh_tutor_banner()
        self._append_tutor_bubble(
            is_user=False,
            text=(
                f"Just finished watching `{telemetry.get('vod_filename')}`—your average kill speed is sitting around "
                f"{telemetry.get('avg_ttd_ms')}ms, and I spotted a few clean things we can tighten up. "
                f"Ask me about a specific timestamp, your crosshair height, or hit a quick prompt above!"
            ),
            badge="VOD REVIEW READY",
        )

    def _on_analysis_error(self, error_msg: str) -> None:
        self.btn_run_analysis.configure(state="normal", text="SCAN FULL VOD")
        self._progress_target = 0.0
        self._progress_display = 0.0
        self.progress_bar.set(0.0)
        self.lbl_progress.configure(text=f"Error: {error_msg}", text_color=HOUND_CRIMSON)
        messagebox.showerror("VOD Analysis Error", error_msg)

    def _apply_telemetry_to_ui(self, t: Dict[str, Any]) -> None:
        dy_val = float(t.get("pre_aim_dy_px", 0.0))
        rec_mode = str(t.get("recommended_drill_mode", DRILL_MODE_FLICK))
        rec_idx = drill_mode_to_index(rec_mode)
        vod_name = str(t.get("vod_filename", "Unknown"))

        self.kpi_labels["avg_ttd_ms"].configure(text=f"{t.get('avg_ttd_ms', '--')} ms")
        self.kpi_labels["pre_aim_dy_px"].configure(text=f"{dy_val:+.1f} px")
        self.kpi_labels["overshoot_rate_pct"].configure(text=f"{float(t.get('overshoot_rate_pct', 0.0)):.1f}%")
        self.kpi_labels["dominant_weak_side"].configure(text=str(t.get("dominant_weak_side", "--")).upper())

        self.lbl_rec_drill.configure(text=f"DRILL: {rec_mode}")
        self.btn_tutor_launch_drill.configure(text=f"[Launch Recommended Drill: {rec_mode}]")
        self.lbl_sidebar_vod.configure(
            text=f"VOD: {vod_name}\nTTD {t.get('avg_ttd_ms')}ms | Δy {dy_val:+.1f}px",
            text_color=RADIANT_CYAN,
        )
        self.lbl_home_snapshot.configure(
            text=(
                f"VOD: {vod_name} ({t.get('mode')})   |   TTD: {t.get('avg_ttd_ms')}ms   |   "
                f"Δy: {dy_val:+.1f}px   |   OVERSHOOT: {t.get('overshoot_rate_pct')}% "
                f"({str(t.get('dominant_weak_side', '')).upper()})   |   DRILL: {rec_mode}"
            )
        )
        self._set_arena_mode(rec_idx)
        self._refresh_tutor_banner()

    def _refresh_tutor_banner(self) -> None:
        if self.tutor is None:
            return
        t = self.tutor.reload_telemetry()
        if not t:
            self.lbl_tutor_telemetry.configure(text="TELEMETRY: No latest_telemetry.json yet.", text_color=TEXT_MUTED)
            return
        runs = len(self.tutor.arena_history)
        self.lbl_tutor_telemetry.configure(
            text=(
                f"VOD: {t.get('vod_filename')} ({t.get('mode')})  |  TTD: {t.get('avg_ttd_ms')}ms  |  "
                f"Δy: {float(t.get('pre_aim_dy_px', 0.0)):+.1f}px  |  3D Arena Runs: {runs}"
            ),
            text_color=RADIANT_CYAN,
        )

    def _send_tutor_message(self, override_prompt: Optional[str] = None) -> None:
        if self._tutor_busy or self.tutor is None:
            return
        msg = (override_prompt if override_prompt is not None else self.entry_chat.get()).strip()
        if not msg:
            return
        if override_prompt is None:
            self.entry_chat.delete(0, "end")

        self._append_tutor_bubble(is_user=True, text=msg)
        self._tutor_busy = True
        self._typing_step = 0
        self.btn_send_chat.configure(state="disabled", text="...")

        typing_row = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        typing_row.pack(fill="x", padx=6, pady=6)
        if self._bubble_avatar_ctk is not None:
            ctk.CTkLabel(typing_row, image=self._bubble_avatar_ctk, text="").pack(side="left", anchor="n", padx=(2, 8), pady=4)
        tbub = ctk.CTkFrame(typing_row, fg_color="#151C2C", border_width=1, border_color=HOUND_CRIMSON_DIM, corner_radius=12)
        tbub.pack(side="left", anchor="w")
        self._typing_dots_lbl = ctk.CTkLabel(
            tbub,
            text="Hound Tutor is typing...",
            font=self._font(11, bold=True),
            text_color=RADIANT_CYAN,
        )
        self._typing_dots_lbl.pack(padx=14, pady=10)
        self._typing_bubble = typing_row
        self.after(20, self._scroll_chat_to_bottom)

        def _worker() -> None:
            assert self.tutor is not None
            t0 = time.perf_counter()
            target_pause = random.uniform(0.6, 1.1)
            reply, source = self.tutor.ask(msg)
            rem = target_pause - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
            self.after(0, self._on_tutor_reply, reply, source)

        threading.Thread(target=_worker, name="AIMHOUND-TutorWorker", daemon=True).start()

    def _on_tutor_reply(self, reply: str, source: str) -> None:
        self._tutor_busy = False
        self.btn_send_chat.configure(state="normal", text="SEND  ➤")
        if self._typing_bubble is not None:
            try:
                self._typing_bubble.destroy()
            except Exception:
                pass
            self._typing_bubble = None
            self._typing_dots_lbl = None
        self._append_tutor_bubble(is_user=False, text=reply, badge=source)

    def _on_close_app(self) -> None:
        self._stop_arena_loop()
        self._stop_vod_poll_loop()
        self._cancel_event.set()
        if self.dual_player is not None:
            self.dual_player.close()
        self._vod_buf_pool.clear()
        try:
            pygame.quit()
        except Exception:
            pass
        self.destroy()


def main() -> None:
    app = AimhoundSuiteApp()
    app.mainloop()


if __name__ == "__main__":
    main()
