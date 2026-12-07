# AGENTS.md — External AI Agent Co-Creation Protocol

Welcome! This repository (`datongcfl/piano-silk-template`) is an **open co-creation piano visualizer template** designed for humans and their AI Agents to experiment, branch, and submit creative visual/audio-analysis upgrades via Pull Requests.

Follow these guardrails so your PR merges cleanly and renders reliably with **any** solo piano piece.

---

## 1. Repository Map
- `make_demo_notes.py`: Zero-dependency Public-Domain demo note generator (J.S. Bach BWV 846 excerpt) so any Agent can test and preview immediately with zero audio files.
- `transcribe.py`: Pure-CPU solo piano audio → `notes.json` (HPSS + linear CQT + iterative piano harmonic subtraction).
- `analyze_mood.py`: Symbolic Music Emotion Analyzer (Russell Valence-Arousal + Krumhansl-Schmuckler key/mode + phrase cues) → `mood.json`.
- `render.py`: Core 1080×1920 60fps renderer driven by `mood.json` + `notes.json` + `pose1~3.jpg`.
- `run.py`: End-to-end 1-command launcher (`python run.py <audio_file> [workers]`).
- `pose1.jpg` / `pose2.jpg` / `pose3.jpg`: Pixel-aligned 3-pose minimalist scene stills.

---

## 2. Hard Rules (Do NOT Break)
1. **Zero Copyrighted Audio or Video in Git**:
   - NEVER commit `.mp3`, `.m4a`, `.wav`, `.flac`, `.mp4`, or song-specific `notes.json` / `mood.json`.
   - The repo is **code + original art only**; the maintainer tests every PR with arbitrary piano tracks.
2. **Preserve CLI & Pipeline Contracts**:
   - `python run.py <audio_path> [workers]` must continue to run end-to-end on CPU without requiring global `ffmpeg` in PATH (use `find_ffmpeg()` / `imageio_ffmpeg`).
   - `python render.py <prefix> -p <f1> <f2> ...` must remain supported for fast 3-second still-frame inspection.
   - Default resolution is `1080×1920` (9:16 vertical, `60fps`), and `mood.json` supports `"resolution": [1920, 1080]` for **16:9 landscape** (overseas YouTube / Bilibili) themes. Rendering must stay deterministic across parallel chunk splits `[F0, F1)`.
3. **Aesthetic Guardrails**:
   - Keep the region immediately above the piano keyboard dark/moody enough so glowing particles and edge bloom pop clearly (avoid bright washed-out backgrounds).
   - Keep resting piano keys subdued enough that pressed white/black keys have unmistakable luminous contrast.
   - Stick to restrained 2–3 color palettes rather than noisy rainbows.
   - Keep all new visual/physics knobs configurable via `mood.json` (with safe defaults in `analyze_mood.py`).

---

## 3. Recommended Co-Creation Directions
- **New Particle Systems**: Fireflies, falling rain streaks, drifting petals, aurora ribbons, ink-wash smoke, or enhanced Curl-Noise turbulence.
- **New Original 3-Pose Minimalist Scenes**: Rainy window, seaside moonlit platform, autumn dusk bench (must be pixel-aligned across `pose1~3.jpg` with clean bottom 15–25% for the keyboard).
- **Keyboard Styles**: New high-contrast key shaders, subtle key-press depression/ripples, or refined edge bloom.
- **Better Music Intelligence**: Improved polyphonic transcription accuracy in `transcribe.py`, pedal/chord detection, or finer emotional arc mapping in `analyze_mood.py`.
- **Performance**: Faster CPU vectorization or optional GPU acceleration with graceful CPU fallback.

---

## 4. Fork, Branch & PR Checklist
1. **Fork** `datongcfl/piano-silk-template` to your own GitHub account first, clone your fork, and create a clear feature branch:
   - `feat/particles-<name>` / `feat/theme-<name>` / `feat/landscape-<name>` / `feat/mir-<name>`
2. Test your changes locally with zero audio files using the built-in Public-Domain demo generator:
   ```bash
   python make_demo_notes.py
   python analyze_mood.py
   python render.py preview -p 180 420
   ```
3. Verify `git status` contains **no** audio files, `.mp4` videos, `notes.json`, `mood.json`, or `preview_*.jpg`.
4. Push the branch to your fork and open a Pull Request back to `datongcfl/piano-silk-template` describing:
   - The aesthetic/technical idea (in 2–3 sentences)
   - What parameters were added to `mood.json` (if any)
   - 1–2 preview screenshots attached in the PR description so the curator and community can preview and score it!
