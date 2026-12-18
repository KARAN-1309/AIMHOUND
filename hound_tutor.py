"""
AIMHOUND // HOUND TUTOR — Human-Style Radiant Valorant Coach (hound_tutor.py)
------------------------------------------------------------------------------
Conversational, supportive, razor-sharp Valorant VOD-review buddy connected to
`./reports/latest_telemetry.json` and `./reports/arena_history.json`.
Uses Gemini API (`GEMINI_API_KEY`) on a background thread with equally natural,
human-voiced Offline Coaching Fallbacks (zero robotic headers or JSON dumps).
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vod_analyzer import (
    DRILL_MODE_FLICK,
    drill_mode_to_index,
    load_arena_history,
    load_latest_telemetry,
)

QUICK_PROMPTS: List[str] = [
    "Audit my worst mechanical mistake from this VOD",
    "How do I fix my pre-aim height (Δy)?",
    "Give me a sensitivity / eDPI recommendation",
    "Build a 15-minute Hound Arena drill routine",
]

DEFAULT_GEMINI_MODEL = os.environ.get("AIMHOUND_GEMINI_MODEL", "gemini-2.5-flash")
VALORANT_YAW_MULT = 0.07

PERSONA_INSTRUCTION = """You are HOUND TUTOR — a real, chill, razor-sharp Valorant coach reviewing the player's VOD with them like a duo partner sitting right next to them.

How you talk:
- Talk naturally like a human gamer/coach. Use short, punchy sentences and a conversational tone ("Alright, I watched that 0:42 fight...", "Honestly, your aim is already snappy...", "Yeah, that smoke push was rough—here's why...").
- NEVER dump robotic bulleted JSON lists or sound like a spreadsheet. Weave numbers in casually when they actually matter (e.g., "you flicked about 19 pixels past her head" instead of "overshoot_rate_pct: 31.4% | delta_x: -19px").
- Always start by acknowledging something genuine or reacting to the specific moment before giving the fix.
- Keep answers concise (3–6 lines max unless they ask for a deep breakdown). End with one quick, natural follow-up question or a casual nudge to hop into a drill (e.g., "Want to run 2 minutes of left-flicks to shake that off, or check the 1:08 round next?").
- Use light, authentic Valorant slang where it fits naturally (swing, wide-peek, dry-push, crosshair placement, tap, eDPI, pop-flash, jiggle) without overdoing it."""

OPENERS: List[str] = [
    "Alright, I just looked over your clip—",
    "Honestly, your raw aim is already pretty snappy, so you're closer than you think.",
    "Okay, real talk after watching that footage:",
    "Yeah, I see exactly what's happening in those fights.",
    "Good news first—your reaction speed isn't the issue here at all.",
    "Pulling up your clip now—one thing jumped out right away.",
    "Nice, let's break this down quick like a duo VOD review.",
    "I watched your swings back—this is actually a super clean fix.",
]

TIMESTAMP_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def _pretty_util_name(label: str) -> str:
    clean = label.replace("-", " ").replace("phenoix", "phoenix").strip()
    return clean.title() if clean else "utility"


def _fmt_short_time(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


class HoundTutor:
    """Conversational Radiant-level Valorant coach tied to live VOD & 3D Arena telemetry."""

    def __init__(
        self,
        reports_dir: Optional[Path] = None,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        self.reports_dir = Path(reports_dir) if reports_dir else None
        self.api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model_name = model_name
        self.telemetry: Optional[Dict[str, Any]] = None
        self.arena_history: List[Dict[str, Any]] = []
        self.history: List[Dict[str, str]] = []
        self._recent_openers: List[int] = []
        self.reload_telemetry()

    @property
    def has_api_key(self) -> bool:
        key = self.api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        return bool(key)

    @property
    def backend_label(self) -> str:
        if self.has_api_key:
            return f"GEMINI LIVE ({self.model_name})"
        return "OFFLINE COACH (Set GEMINI_API_KEY for Gemini)"

    def reload_telemetry(self) -> Optional[Dict[str, Any]]:
        """Reloads `./reports/latest_telemetry.json` and `./reports/arena_history.json`."""
        self.telemetry = load_latest_telemetry(self.reports_dir)
        self.arena_history = load_arena_history(self.reports_dir)
        return self.telemetry

    def set_telemetry(self, telemetry: Dict[str, Any]) -> None:
        self.telemetry = telemetry
        self.arena_history = load_arena_history(self.reports_dir)

    def get_recommended_drill_mode(self) -> str:
        if self.telemetry and self.telemetry.get("recommended_drill_mode"):
            return str(self.telemetry["recommended_drill_mode"])
        return DRILL_MODE_FLICK

    def get_recommended_drill_index(self) -> int:
        if self.telemetry and isinstance(self.telemetry.get("recommended_drill_index"), int):
            return int(self.telemetry["recommended_drill_index"])
        return drill_mode_to_index(self.get_recommended_drill_mode())

    def reset_history(self) -> None:
        self.history.clear()

    def _pick_opener(self) -> str:
        """Rotates natural reaction openers so recent replies never start the same way."""
        recent = set(self._recent_openers[-3:])
        choices = [i for i in range(len(OPENERS)) if i not in recent]
        if not choices:
            choices = list(range(len(OPENERS)))
        idx = random.choice(choices)
        self._recent_openers.append(idx)
        self._recent_openers = self._recent_openers[-4:]
        return OPENERS[idx]

    def build_system_prompt(self) -> str:
        """Combines the exact human coach persona with private live VOD & 3D Arena context."""
        telemetry_block = (
            json.dumps(self.telemetry, indent=2)
            if self.telemetry
            else '{"status": "NO_VOD_ANALYZED_YET"}'
        )
        arena_block = json.dumps(self.arena_history[-5:], indent=2) if self.arena_history else "[]"
        return (
            f"{PERSONA_INSTRUCTION}\n\n"
            "Available 3D Hound Arena drills you can casually recommend:\n"
            "- Adaptive Flick Lab (weak-side micro-flicks)\n"
            "- 3D Head-Height Corridor (crosshair placement / pre-aim height)\n"
            "- Anti-Flash 3D Turn (turning >90° on pop-flashes)\n"
            "- Micro-Cluster Burst (tight multi-target micro-adjusts)\n"
            "- Reactive Tracking Wave (AD-AD jiggle tracking)\n"
            "- Endless Survival Ramp (high-pace wave endurance)\n\n"
            "Private live telemetry context (weave naturally into conversation, NEVER dump raw keys):\n"
            f"Latest VOD: {telemetry_block}\n"
            f"Recent 3D Arena runs: {arena_block}\n"
        )

    def ask(self, user_message: str) -> Tuple[str, str]:
        """
        Sends `user_message` to Gemini (if `GEMINI_API_KEY` is set) or falls back
        to the human-voiced Offline Coach. Returns `(reply_text, source_tag)`.
        """
        prompt = (user_message or "").strip()
        if not prompt:
            return (
                "Hey—drop a timestamp, ask about your crosshair placement, or tell me which fight felt off and we'll look at it together.",
                "COACH",
            )

        self.reload_telemetry()

        api_key = self.api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            reply = self._ask_gemini(api_key, prompt)
            if reply:
                self.history.append({"role": "user", "text": prompt})
                self.history.append({"role": "model", "text": reply})
                self.history = self.history[-16:]
                return reply, "GEMINI"

        reply = self._offline_reply(prompt)
        self.history.append({"role": "user", "text": prompt})
        self.history.append({"role": "model", "text": reply})
        self.history = self.history[-16:]
        return reply, "COACH"

    def _ask_gemini(self, api_key: str, prompt: str) -> Optional[str]:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            transcript_lines = []
            for turn in self.history[-8:]:
                speaker = "Player" if turn["role"] == "user" else "Hound Tutor"
                transcript_lines.append(f"{speaker}: {turn['text']}")
            transcript_lines.append(f"Player: {prompt}")

            response = client.models.generate_content(
                model=self.model_name,
                contents="\n\n".join(transcript_lines),
                config=types.GenerateContentConfig(
                    system_instruction=self.build_system_prompt(),
                    temperature=0.65,
                ),
            )
            text = getattr(response, "text", None)
            if text and text.strip():
                return text.strip()
        except Exception:
            return None
        return None

    def _find_event_near_timestamp(self, target_sec: float, events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not events:
            return None
        nearest = min(events, key=lambda e: abs(float(e.get("timestamp_sec", 0.0)) - target_sec))
        if abs(float(nearest.get("timestamp_sec", 0.0)) - target_sec) <= 15.0:
            return nearest
        return nearest

    def _offline_reply(self, prompt: str) -> str:
        """Human-voiced, chill Radiant duo-coach responses grounded in live telemetry."""
        opener = self._pick_opener()

        if not self.telemetry:
            return (
                f"{opener} I don't have a clip loaded yet, so I'm flying blind for a second.\n"
                "Toss any Valorant clip into the Dual VOD Analyzer and run a quick scan—even a 10-second duel works.\n"
                "Once that's in, I can call out your exact swings, crosshair height, and smokes. Want to hop into 3D Arena to warm up while you grab a clip?"
            )

        t = self.telemetry
        vod = str(t.get("vod_filename", "your clip"))
        ttd = int(t.get("avg_ttd_ms", 188))
        dy = float(t.get("pre_aim_dy_px", -7.2))
        overshoot = float(t.get("overshoot_rate_pct", 31.4))
        weak_side = str(t.get("dominant_weak_side", "left")).lower()
        rec_drill = self.get_recommended_drill_mode()
        events = t.get("utility_events", []) or []

        flashes = [e for e in events if e.get("category") == "flash"]
        smokes = [e for e in events if e.get("category") in ("smoke", "wall")]
        q = prompt.lower()

        arena_shoutout = ""
        if self.arena_history:
            last_run = self.arena_history[-1]
            arena_shoutout = (
                f" Also saw your last {last_run.get('mode', 'Arena').title()} run "
                f"({last_run.get('avg_ttd_ms', 0)}ms TTD at {last_run.get('accuracy_pct', 0)}% acc)—nice reps."
            )

        # 0. Specific timestamp question (e.g., "what happened at 0:42?")
        ts_match = TIMESTAMP_RE.search(prompt)
        if ts_match:
            mins, secs = int(ts_match.group(1)), int(ts_match.group(2))
            asked_sec = mins * 60 + secs
            asked_str = f"{mins}:{secs:02d}"
            ev = self._find_event_near_timestamp(asked_sec, events)
            if ev:
                ev_name = _pretty_util_name(str(ev.get("label", "utility")))
                ev_time = _fmt_short_time(float(ev.get("timestamp_sec", asked_sec)))
                cat = str(ev.get("category", "utility"))
                if cat == "flash":
                    return (
                        f"Alright, I checked right around {asked_str}—that {ev_name} popped at {ev_time} while you were taking space.\n"
                        "Instead of holding the angle and eating the blind, commit to a crisp 90-degree whip the instant you hear the cue, then re-swing once it pops.\n"
                        f"Your first-shot speed is already solid (~{ttd}ms), so dodging that flash wins you the duel for free.\n"
                        "Want to run 2 minutes of Anti-Flash 3D Turn to build that reflex, or check another timestamp?"
                    )
                if cat in ("smoke", "wall"):
                    return (
                        f"Yeah, looking around {asked_str}—that {ev_name} at {ev_time} made that dry-push super awkward.\n"
                        f"When you step through or hold a smoke edge, keep your crosshair about {abs(dy):.0f} pixels higher so you're already at head level the second someone swings.\n"
                        "Pair it with a quick jiggle for info instead of committing blind.\n"
                        "Want to jump into 3D Head-Height Corridor to lock that pre-aim in, or review the next fight?"
                    )
            if overshoot >= 10.0 and abs(dy) >= 2.0:
                mech_line = (
                    f"Across the clip you're slightly over-flicking on your {weak_side} swings (about {overshoot:.0f}% of duels) "
                    f"and sitting roughly {abs(dy):.0f}px {'low' if dy < 0 else 'high'}."
                )
            elif overshoot >= 10.0:
                mech_line = (
                    f"Across the clip your crosshair height is clean, you're just slightly over-flicking on {weak_side} swings "
                    f"(around {overshoot:.0f}% of duels)."
                )
            elif abs(dy) >= 2.0:
                mech_line = (
                    f"Your stopping power is steady, just watch your passive crosshair—it's sitting roughly {abs(dy):.0f}px "
                    f"{'below' if dy < 0 else 'above'} head level before contact."
                )
            else:
                mech_line = (
                    f"Your raw control actually looked super steady in {vod} (~{ttd}ms TTD), so that fight mostly came down to peek timing and spacing."
                )
            return (
                f"I scrubbed right around {asked_str} in {vod}—there wasn't heavy util there, so it came down to a pure mechanics duel.\n"
                f"{mech_line}\n"
                "Stay patient on the swing, isolate one angle at a time, and let the crosshair settle before you tap.\n"
                f"Want to run a quick 2-minute set of {rec_drill.title()}, or scrub to another moment?"
            )

        # 1. Worst mechanical mistake / VOD audit
        if any(k in q for k in ("worst", "mistake", "audit", "weakness", "problem", "wrong")):
            low_high = "below head level" if dy < 0 else "above head level"
            util_bit = ""
            if flashes:
                f0 = flashes[0]
                util_bit = f" You also had a {_pretty_util_name(str(f0.get('label', 'flash')))} pop around {_fmt_short_time(float(f0.get('timestamp_sec', 0)))} mid-fight."
            if overshoot >= 20.0:
                main_leak = (
                    f"The biggest thing costing you duels is over-flicking to your {weak_side}—you're sweeping past the head on roughly {overshoot:.0f}% of fights and having to micro-correct back, "
                    f"which drags your time-to-damage out to around {ttd}ms."
                )
            elif abs(dy) >= 4.0:
                main_leak = (
                    f"The biggest leak right now is passive crosshair placement—you're floating about {abs(dy):.0f} pixels {low_high}, "
                    f"so every swing turns into a diagonal flick instead of an easy horizontal tap."
                )
            else:
                main_leak = (
                    f"Your fundamentals actually look super clean in {vod}—average TTD is sitting around {ttd}ms with steady control, "
                    "so now it's just about tightening your micro-adjust speed on wide swings."
                )
            return (
                f"{opener}\n"
                f"{main_leak}{util_bit}{arena_shoutout}\n"
                f"Fix the deceleration on your {weak_side} swings first and you'll instantly shave 20–30ms off your kills.\n"
                f"Want to hop into 2 minutes of {rec_drill.title()} to shake that off, or check your pre-aim height next?"
            )

        # 2. Pre-aim height / Δy fix
        if any(k in q for k in ("pre-aim", "preaim", "height", "dy", "Δy", "head", "crosshair")):
            if abs(dy) < 2.5:
                return (
                    f"{opener} Honestly, your crosshair height is already dialed in—you're within about {abs(dy):.1f} pixels of head level.\n"
                    "Keep using map trim lines and box tops as anchors when you slice corners so you never dip when rotating.\n"
                    "Want to stress-test it against peeking bots in 3D Head-Height Corridor, or dial in your eDPI?"
                )
            nudge = "bump your crosshair up" if dy < 0 else "drop your crosshair down"
            return (
                f"{opener} Your flick speed is already there, you're just making fights harder than they need to be.\n"
                f"In {vod}, your resting crosshair sits about {abs(dy):.0f} pixels {'too low' if dy < 0 else 'too high'} before contact, so you're correcting vertically AND horizontally at the same time.\n"
                f"Next few rounds, consciously {nudge} a tiny bit using crate seams and wall trim as head-height anchors—when someone swings, it should just be a clean horizontal tap.\n"
                "Want to run a couple quick sets in 3D Head-Height Corridor to lock that elevation into muscle memory?"
            )

        # 3. Sensitivity / eDPI recommendation
        if any(k in q for k in ("sens", "edpi", "dpi", "yaw", "mouse")):
            if overshoot >= 25.0:
                rec = (
                    f"Since you're overshooting around {overshoot:.0f}% of your {weak_side}-side flicks, your stopping power is a touch loose—try nudging your sens down by 0.02 to 0.04 "
                    "(aiming around 240–300 eDPI, like 0.30–0.375 on 800 DPI)."
                )
            elif ttd > 210:
                rec = (
                    f"Your control looks steady (only {overshoot:.0f}% overshoot), so if wide swings feel sluggish around {ttd}ms, "
                    "try bumping your sens up by 0.02 (around 280–340 eDPI, or 0.35–0.425 on 800 DPI)."
                )
            else:
                rec = (
                    f"Your numbers look super balanced right now ({ttd}ms TTD and {overshoot:.0f}% overshoot)—I'd stay parked right in the 260–320 eDPI sweet spot "
                    "(0.325–0.40 on 800 DPI) instead of sens-hopping."
                )
            return (
                f"{opener}\n"
                f"{rec}\n"
                "Jump into the 3D Arena and use the Up/Down arrow keys while flicking—keep whichever sens lets you stop dead on the head without fighting your wrist.\n"
                "Want to test that live in Adaptive Flick Lab right now, or look at a full warmup routine?"
            )

        # 4. 15-minute Hound Arena drill routine
        if any(k in q for k in ("15", "routine", "plan", "drill", "warmup", "schedule")):
            return (
                f"{opener} Here's a tight 15-minute 3D Arena block built straight off {vod}—nothing bloated, just the reps that actually transfer to ranked:\n"
                f"First 5 mins: Adaptive Flick Lab (press [G] for fresh seeds) focusing purely on smooth stops on your {weak_side} swings to knock that {overshoot:.0f}% overshoot down.\n"
                f"Next 4 mins: 3D Head-Height Corridor to erase that {abs(dy):.0f}px vertical drift while bots peek around cover pillars.\n"
                "Next 3 mins: Anti-Flash 3D Turn so whipping 90° on pop-flashes feels automatic, then finish with 3 mins of Reactive Tracking Wave for clean AD-AD gunfights."
                f"{arena_shoutout}\n"
                f"Ready to click [Launch Recommended Drill] and knock out the first block?"
            )

        # 5. Smokes, flashes, utility questions
        if any(k in q for k in ("smoke", "flash", "util", "wall", "push", "peek")):
            parts = []
            if smokes:
                s0 = smokes[0]
                parts.append(
                    f"Yeah, that {_pretty_util_name(str(s0.get('label', 'smoke')))} around {_fmt_short_time(float(s0.get('timestamp_sec', 0)))} is a classic trap—never dry-push straight out of a fresh smoke unless you've got a flash or teammate trading you."
                )
            if flashes:
                f0 = flashes[0]
                parts.append(
                    f"On that {_pretty_util_name(str(f0.get('label', 'flash')))} at {_fmt_short_time(float(f0.get('timestamp_sec', 0)))}, commit to a fast >90° camera flick the instant you see or hear it, then snap right back to head level."
                )
            if not parts:
                parts.append(
                    "I didn't catch major smoke or flash chaos in that specific clip, which actually means you've got clean space to play off your crosshair placement."
                )
                parts.append(
                    "When smokes do go up, hold the exit edge slightly wide with head-level pre-aim instead of hugging the gray."
                )
            return (
                f"{opener}\n"
                + " ".join(parts)
                + "\nWant to drill that in Anti-Flash 3D Turn, or ask about another moment from the clip?"
            )

        # Default conversational response weaving live telemetry casually
        if overshoot >= 10.0 or abs(dy) >= 2.0:
            focus_bits = []
            if overshoot >= 10.0:
                focus_bits.append(f"cleaning up that {weak_side}-side overshoot (~{overshoot:.0f}%)")
            if abs(dy) >= 2.0:
                focus_bits.append(f"keeping your crosshair roughly {abs(dy):.0f}px {'higher' if dy < 0 else 'lower'} before you swing")
            gain_line = f"The quickest rank-up gain for you right now is {' and '.join(focus_bits)}.{arena_shoutout}"
        else:
            gain_line = f"Your mechanics already look steady here—now it's just about sharpening micro-adjust speed on wide swings.{arena_shoutout}"
        return (
            f"{opener} Watching {vod}, your raw speed is right around {ttd}ms—solid base to build on.\n"
            f"{gain_line}\n"
            f"Want to run 2 minutes of {rec_drill.title()} to lock that in, or ask about a specific timestamp or smoke play?"
        )
