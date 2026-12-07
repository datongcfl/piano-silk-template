"""Symbolic Music Emotion Analyzer (Russell Valence-Arousal + Krumhansl-Schmuckler).

Reads a notes.json file and generates mood.json to drive piano-silk-template visuals:
- Musical emotion metrics (Arousal, Valence, Key/Mode, Tempo/Density)
- Aesthetic Curl-Noise particle physics (lifespan, drag, turbulence matched to tempo)
- Restraint 2-3 color palette arc (warm gold -> moonlight white -> ice blue)
- Automatic musical phrase boundary detection for 3-pose character emotion cues

Usage:
    python analyze_mood.py [notes.json] [mood.json] [--theme silk|moonlit]
"""
import argparse
import json
import os
import numpy as np

# Krumhansl-Kessler tonal pitch-class profiles (C, C#, D, ..., B)
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
THEMES = ("silk", "moonlit")


def detect_key_mode(notes):
    """Krumhansl-Schmuckler key-finding algorithm weighted by note duration * velocity."""
    hist = np.zeros(12, dtype=np.float64)
    for s, e, p, a in notes:
        dur = max(0.08, min(2.5, e - s))
        hist[int(p) % 12] += dur * (0.35 + 0.65 * float(a))
    if hist.sum() < 1e-6:
        return "C minor", "minor", -0.3

    best_maj, best_maj_k = -2.0, 0
    best_min, best_min_k = -2.0, 0
    for k in range(12):
        rot = np.roll(hist, -k)
        cmaj = float(np.corrcoef(rot, KK_MAJOR)[0, 1])
        cmin = float(np.corrcoef(rot, KK_MINOR)[0, 1])
        if cmaj > best_maj:
            best_maj, best_maj_k = cmaj, k
        if cmin > best_min:
            best_min, best_min_k = cmin, k

    if best_maj >= best_min:
        key_name = f"{NOTE_NAMES[best_maj_k]} major"
        mode = "major"
    else:
        key_name = f"{NOTE_NAMES[best_min_k]} minor"
        mode = "minor"

    # Normalized mode valence in [-1, 1]
    diff = best_maj - best_min
    mode_val = float(np.clip(diff * 4.5, -1.0, 1.0))
    return key_name, mode, mode_val


def detect_phrase_cues(notes, fin_t):
    """Find natural musical phrase transitions for Pose 1->2 and Pose 2->3."""
    if not notes or fin_t <= 2.0:
        return round(fin_t * 0.35, 2), round(fin_t * 0.72, 2)

    dt = 0.05
    n_steps = max(20, int(fin_t / dt))
    ts = np.arange(n_steps) * dt
    energy = np.zeros(n_steps, dtype=np.float64)
    for s, e, p, a in notes:
        i0 = int(s / dt)
        i1 = min(n_steps, int((e + 0.35) / dt))
        if i0 < n_steps:
            energy[max(0, i0):i1] += a

    # Smooth energy over ~0.6s window
    w = max(3, int(0.6 / dt))
    sm = np.convolve(energy, np.ones(w) / w, mode="same")

    # Pose 2 (head lift): pick a gentle breath/phrase lift in [28%, 48%] of FIN
    a0, a1 = int(n_steps * 0.28), int(n_steps * 0.48)
    # Look for a local valley followed by rising energy (phrase onset)
    grad = np.gradient(sm)
    score2 = grad[a0:a1] - 0.35 * (sm[a0:a1] / (sm.max() + 1e-6))
    t_pose2 = float(ts[a0 + int(np.argmax(score2))]) if a1 > a0 else fin_t * 0.38

    # Pose 3 (hand raised / emotional release): pick entry into climax in [62%, 82%] of FIN
    b0, b1 = int(n_steps * 0.62), int(n_steps * 0.82)
    score3 = sm[b0:b1] + 0.5 * grad[b0:b1]
    t_pose3 = float(ts[b0 + int(np.argmax(score3))]) if b1 > b0 else fin_t * 0.74

    # Snap to nearest note onset within 0.25s for crisp musical feel
    onsets = np.array([n[0] for n in notes])
    def snap(t_val):
        idx = int(np.argmin(np.abs(onsets - t_val)))
        return round(float(onsets[idx] if abs(onsets[idx] - t_val) < 0.28 else t_val), 2)

    return snap(t_pose2), snap(t_pose3)


def analyze(notes_path, theme="silk"):
    J = json.load(open(notes_path, encoding="utf-8"))
    notes = sorted(J["notes"], key=lambda n: n[0])
    dur = float(J["DUR"])
    fin_t = float(J.get("FIN", max(n[0] for n in notes)))

    pitches = np.array([n[2] for n in notes], dtype=np.float64)
    amps = np.array([n[3] for n in notes], dtype=np.float64)
    active_dur = max(1.0, fin_t)

    # 1. Core symbolic features
    nps = len(notes) / active_dur                          # notes per second
    durs = np.array([max(0.05, n[1] - n[0]) for n in notes], dtype=np.float64)
    mean_dur = float(durs.mean())
    amp_mean = float(amps.mean())
    amp_std = float(amps.std())
    pitch_mean = float(pitches.mean())
    pitch_span = float(pitches.max() - pitches.min())
    key_name, mode, mode_val = detect_key_mode(notes)

    # 2. Russell Arousal [0..1]
    # Combines articulation (staccato vs flowing legato), velocity, note density, and dynamics
    f_stacc = np.clip((0.62 - mean_dur) / 0.45, 0.0, 1.0)
    f_dens = np.clip((nps - 2.0) / 8.0, 0.0, 1.0)
    f_vel = np.clip((amp_mean - 0.28) / 0.45, 0.0, 1.0)
    f_dyn = np.clip(amp_std / 0.22, 0.0, 1.0)
    arousal = float(np.clip(0.38 * f_stacc + 0.27 * f_dens + 0.25 * f_vel + 0.10 * f_dyn, 0.0, 1.0))

    # 3. Russell Valence [-1..+1]
    # Primarily driven by major/minor mode, modulated by pitch register and rhythmic vitality
    f_reg = np.clip((pitch_mean - 58.0) / 14.0, -1.0, 1.0)
    valence = float(np.clip(0.68 * mode_val + 0.20 * f_reg + 0.12 * (f_dens * 2.0 - 1.0), -1.0, 1.0))

    # 4. Archetype classification (4 VA quadrants)
    if arousal < 0.52 and valence <= 0.15:
        archetype = "solitude_healing"
        archetype_zh = "孤寂治愈（慢板克制 · 绢本雪夜）"
    elif arousal < 0.52 and valence > 0.15:
        archetype = "nostalgic_warm"
        archetype_zh = "温柔怀旧（舒缓暖意 · 暮光微光）"
    elif arousal >= 0.52 and valence >= 0.0:
        archetype = "radiant_uplift"
        archetype_zh = "明朗跃动（轻快流光 · 暖金星尘）"
    else:
        archetype = "dramatic_surge"
        archetype_zh = "深沉激昂（强张力 · 疾风星流）"

    t_pose2, t_pose3 = detect_phrase_cues(notes, fin_t)

    # 5. Aesthetic parameter mapping (grounded in SeeMusic/Keysight & Palmer cross-modal rules)
    # Slow pieces -> long particle lifespan + gentle large-scale curl ribbons
    # Fast pieces -> shorter lifespan + higher drag so screen stays clean
    lifespan = round(float(3.0 - 1.5 * arousal), 2)
    curl_strength = round(float(48.0 + 55.0 * arousal), 1)
    curl_scale = round(float(0.0042 + 0.0018 * arousal), 5)
    drag = round(float(0.978 - 0.022 * arousal), 4)
    upward_speed = round(float(58.0 + 75.0 * arousal), 1)
    spawn_per_note = int(round(22 - 8 * arousal))  # fewer per note when notes are dense

    # Restraint 2-3 color palette (BGR 0..255) matching ivory-glow piano + silk night
    # Warm gold (left) -> moonlight ivory (mid) -> ice blue (right), gently warmed by positive valence
    warm_shift = float(np.clip(valence, -0.5, 0.8))
    key_left_bgr = [
        int(np.clip(75 - 15 * warm_shift, 40, 110)),
        int(np.clip(198 + 12 * warm_shift, 175, 225)),
        255,
    ]
    key_mid_bgr = [248, 248, 250]
    key_right_bgr = [
        255,
        int(np.clip(182 + 18 * warm_shift, 155, 215)),
        int(np.clip(102 + 25 * warm_shift, 75, 145)),
    ]

    mood = {
        "schema": "piano-silk-mood-v1",
        "source_notes": os.path.basename(notes_path),
        "music_analysis": {
            "duration_sec": round(dur, 2),
            "finale_sec": round(fin_t, 2),
            "note_count": len(notes),
            "notes_per_sec": round(nps, 2),
            "pitch_range": [int(pitches.min()), int(pitches.max())],
            "velocity_mean": round(amp_mean, 3),
            "detected_key": key_name,
            "mode": mode,
            "arousal": round(arousal, 3),
            "valence": round(valence, 3),
            "archetype": archetype,
            "archetype_zh": archetype_zh,
        },
        "scene": {
            "resolution": [1080, 1920],
            "poses": ["pose1.jpg", "pose2.jpg", "pose3.jpg"],
            "char_roi_norm": [0.315, 0.574, 0.594, 0.792],
            "pose_cues_sec": {
                "t_pose2": t_pose2,
                "t_pose3": t_pose3,
                "dissolve_sec": round(float(0.85 - 0.35 * arousal), 2),
            },
            "lamp_xy_norm": [0.424, 0.557],
            "moon_xy_norm": [0.746, 0.169],
            "ambient_min": round(float(0.28 + 0.10 * max(0.0, valence)), 2),
            "ambient_max": 0.96,
            "push_zoom": round(float(0.035 + 0.020 * arousal), 3),
        },
        "particles": {
            "curl_stardust": {
                "enabled": True,
                "spawn_per_note": spawn_per_note,
                "lifespan_sec": lifespan,
                "curl_scale": curl_scale,
                "curl_strength": curl_strength,
                "upward_speed": upward_speed,
                "drag": drag,
                "glow_intensity": round(float(0.85 + 0.25 * arousal), 2),
            },
            "snow": {
                "enabled": archetype in ("solitude_healing", "nostalgic_warm"),
                "far_count": 220,
                "near_count": 32,
                "base_speed": round(float(0.32 + 0.45 * arousal), 2),
            },
        },
        "keyboard": {
            "style": "ivory_glow",
            "height_ratio": 0.145,
            "edge_bar_glow": True,
            "palette_bgr": {
                "left_warm": key_left_bgr,
                "mid_ivory": key_mid_bgr,
                "right_cool": key_right_bgr,
            },
        },
    }
    if theme == "moonlit":
        mood["scene"].update({
            "ambient_scale": 0.64,
            "fixture_light": 0.56,
            "lower_shade": 0.68,
            "finale_light": 0.08,
            "particle_light_strength": 0.31,
            "particle_light_radius": 0.046,
        })
        mood["particles"]["curl_stardust"].update({
            "spawn_per_note": round(spawn_per_note * 0.83),
            "emit_frames": 5,
            "lifespan_sec": round(lifespan * 0.95, 2),
            "curl_strength": round(curl_strength * 0.85, 1),
            "upward_speed": round(upward_speed * 0.89, 1),
            "glow_intensity": round(float(1.02 + 0.25 * arousal), 2),
            "trail_weights": [1.0, 0.67, 0.43, 0.25, 0.12, 0.05],
        })
        mood["particles"]["snow"].update({"far_count": 88, "near_count": 12})
        mood["keyboard"].update({
            "height_ratio": 0.123,
            "resting_brightness": 0.74,
            "edge_idle_glow": 0.28,
            "palette_bgr": {
                "left_warm": [72, 174 + round(15 * warm_shift), 255],
                "mid_ivory": [151, 216, 255],
                "right_cool": [238, 179 + round(18 * warm_shift), 118],
            },
        })
    return mood


if __name__ == "__main__":
    D = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Analyze piano notes and build a visual mood.")
    parser.add_argument("notes", nargs="?", default=os.path.join(D, "notes.json"))
    parser.add_argument("output", nargs="?", default=os.path.join(D, "mood.json"))
    parser.add_argument("--theme", choices=THEMES, default="silk")
    args = parser.parse_args()
    in_path, out_path = args.notes, args.output
    mood = analyze(in_path, args.theme)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mood, f, ensure_ascii=False, indent=2)
    ma = mood["music_analysis"]
    pc = mood["scene"]["pose_cues_sec"]
    pt = mood["particles"]["curl_stardust"]
    print(f"[{ma['source_notes'] if 'source_notes' in ma else os.path.basename(in_path)}] "
          f"Key={ma['detected_key']} | Arousal={ma['arousal']} Valence={ma['valence']} "
          f"=> {ma['archetype']} ({ma['archetype_zh']})")
    print(f"  Pose cues: pose2@{pc['t_pose2']}s, pose3@{pc['t_pose3']}s (dissolve {pc['dissolve_sec']}s)")
    print(f"  Curl dust: life={pt['lifespan_sec']}s, speed={pt['upward_speed']}, curl={pt['curl_strength']}, drag={pt['drag']}, snow={mood['particles']['snow']['enabled']}")
