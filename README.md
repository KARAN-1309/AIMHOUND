# AIMHOUND // Valorant AI Training Suite

A standalone, Vanguard-safe Windows desktop suite combining a **144 FPS 3D First-Person Aim Trainer**, a **DirectML GPU-Accelerated 55-Class YOLOv11s Dual VOD Analyzer**, and a **Telemetry-Connected AI Coach (`HOUND TUTOR`)** in one glassmorphic application.

## Core Modules

- **3D Hound Arena (`aimhound_trainer.py`)**
  - Vectorized NumPy 3D shooting range (`103°` Valorant FOV, `0.07°/count` exact yaw & pitch math) running at 144 FPS.
  - 6 auto-generated procedural drills (`[G]` regenerates seed):
    1. `ADAPTIVE FLICK LAB` (70% weak-side bias from VOD telemetry)
    2. `3D HEAD-HEIGHT CORRIDOR` (procedural 3D cover pillars at `Δy = 0`)
    3. `ANTI-FLASH 3D TURN` (`>90°` camera flick within 320 ms)
    4. `MICRO-CLUSTER BURST`
    5. `REACTIVE TRACKING WAVE`
    6. `ENDLESS SURVIVAL RAMP`
  - Persists session history to `./reports/arena_history.json`.

- **Side-by-Side Dual VOD Analyzer (`vod_analyzer.py`)**
  - Synchronized `RAW GAMEPLAY` | `AIMHOUND CV VISION` dual-viewport player powered by `models/best.onnx` (55 trained Valorant classes via ONNX Runtime DirectML GPU).
  - Interactive timescale scrubber with Play/Pause (`SPACE`), `-1F`/`+1F` (`←`/`→`), speed control (`0.25×`/`0.5×`/`1.0×`), clickable colored event markers, and 7 live CV layer toggles (`<10 ms` cached redraw).
  - Adaptive frame-stride full-VOD telemetry scanner saving to `./reports/latest_telemetry.json`.

- **HOUND TUTOR AI Coach (`hound_tutor.py`)**
  - Conversational Radiant duo-coach connected live to both VOD telemetry and 3D Arena history.
  - Supports Gemini API (`GEMINI_API_KEY`) with a natural human-voiced offline coaching fallback.

- **Unified Glassmorphic Hub (`aimhound_hub.py`)**
  - 5-second frosted-glass boot sequence with DirectML shader warm-up, Gaussian-blurred `GlassCard` panels, and single-window navigation across `HOME`, `3D HOUND ARENA`, `DUAL VOD ANALYZER`, and `HOUND TUTOR`.

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python aimhound_hub.py
```

*(Optional)* Set `GEMINI_API_KEY` in your environment variables to enable live Gemini coaching in **HOUND TUTOR**.

## Build Standalone Windows Executable

```powershell
pyinstaller --onefile --windowed --clean --name "AIMHOUND_Suite" ^
  --icon="assets/aimhound.ico" ^
  --add-data "assets;assets" ^
  --add-data "models;models" ^
  --exclude-module matplotlib --exclude-module scipy --exclude-module pandas ^
  --exclude-module sympy --exclude-module mpmath --exclude-module tkinter.test ^
  aimhound_hub.py
```
