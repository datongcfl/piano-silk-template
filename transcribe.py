"""Polyphonic Solo Piano Audio -> notes.json Transcriber (Pure CPU via librosa).

Uses HPSS harmonic separation + linear-amplitude CQT attack flux +
Iterative Piano Harmonic Subtraction (suppressing 2nd through 8th overtones:
+12, +19, +24, +28, +31, +34, +36 semitones) to avoid false high-note clutter.

Usage:
    python transcribe.py seg.m4a notes.json
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
import librosa


def find_ffmpeg():
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff and os.path.isfile(env_ff):
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and os.path.isfile(ff):
            return ff
    except Exception:
        pass
    return "ffmpeg"


def load_audio_mono(path, sr=22050):
    """Load any audio format via ffmpeg -> wav -> librosa for cross-platform reliability."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.check_call(
            [find_ffmpeg(), "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", str(sr), wav_path]
        )
        y, _ = librosa.load(wav_path, sr=sr, mono=True)
    finally:
        if os.path.isfile(wav_path):
            os.remove(wav_path)
    return y, sr


# Piano harmonic series offsets (semitones) and conservative subtraction weights
HARMONIC_TEMPLATE = [
    (12, 0.72),  # 2nd harmonic (octave)
    (19, 0.55),  # 3rd harmonic (octave + 5th)
    (24, 0.45),  # 4th harmonic (2 octaves)
    (28, 0.35),  # 5th harmonic (2 octaves + maj 3rd)
    (31, 0.28),  # 6th harmonic
    (34, 0.20),  # 7th harmonic
    (36, 0.22),  # 8th harmonic
]


def transcribe_piano(audio_path, out_json_path):
    y, sr = load_audio_mono(audio_path, sr=22050)
    dur = float(len(y) / sr)

    # Separate harmonic piano resonance from percussive key-thump noise
    y_harm = librosa.effects.harmonic(y, margin=2.0)

    hop = 256  # ~11.6ms frame step
    fmin = librosa.midi_to_hz(21)  # A0 (MIDI 21)
    C_raw = np.abs(librosa.cqt(y_harm, sr=sr, hop_length=hop, fmin=fmin, n_bins=88, bins_per_octave=12))
    # Normalize linear magnitude (preserves true fundamental-to-overtone amplitude ratios)
    c_max = float(np.percentile(C_raw, 99.8)) + 1e-8
    C_lin = np.clip(C_raw / c_max, 0.0, 1.5)

    # Global onset detection on original signal (captures crisp hammer attacks)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop,
        backtrack=False, delta=0.085, wait=5
    )

    times = librosa.frames_to_time(np.arange(C_lin.shape[1]), sr=sr, hop_length=hop)
    notes = []
    min_b, max_b = 28 - 21, 90 - 21  # MIDI 28..90

    for of in onset_frames:
        if of >= C_lin.shape[1] - 2:
            continue
        w0, w1 = max(0, of), min(C_lin.shape[1], of + 4)
        p0, p1 = max(0, of - 4), max(1, of)

        # Attack spectrum: positive linear amplitude jump at this onset
        peak_spec = C_lin[:, w0:w1].max(axis=1)
        prev_spec = C_lin[:, p0:p1].min(axis=1)
        attack = np.maximum(0.0, peak_spec - 0.65 * prev_spec)

        frame_max = float(attack[min_b:max_b + 1].max())
        if frame_max < 0.065:
            continue

        rem = attack.copy()
        picked = []

        # Iterative harmonic subtraction: extract strongest true fundamentals first
        for _ in range(4):  # max 4 simultaneous new notes per onset
            # Find local peaks in residual attack spectrum
            best_b, best_val = -1, 0.0
            for b in range(min_b, max_b + 1):
                v = float(rem[b])
                # High register (> MIDI 80) requires stronger attack purity to reject upper overtones
                min_thr = max(0.075, frame_max * (0.34 if b + 21 > 80 else 0.22))
                if v < min_thr or peak_spec[b] < 0.085:
                    continue
                if v >= rem[b - 1] and v >= rem[b + 1]:
                    # Slight preference for lower fundamental when a fundamental and its octave tie
                    score = v * (1.06 if b + 21 < 68 else 1.0)
                    if score > best_val:
                        best_val = score
                        best_b = b
            if best_b < 0:
                break

            # Cross-check against already-sustaining lower notes in peak_spec (prevents sustained overtones)
            is_sustained_overtone = False
            for h_off, h_w in HARMONIC_TEMPLATE:
                low_b = best_b - h_off
                if low_b >= min_b and peak_spec[low_b] > peak_spec[best_b] * 1.15 and rem[best_b] < peak_spec[low_b] * h_w:
                    is_sustained_overtone = True
                    break
            if is_sustained_overtone:
                rem[best_b] = 0.0
                continue

            val_mag = float(peak_spec[best_b])
            picked.append((best_b, val_mag))

            # Subtract fundamental + ±1 bin CQT leak
            rem[max(0, best_b - 1):min(88, best_b + 2)] = 0.0
            # Subtract full harmonic series of this fundamental from residual
            for h_off, h_w in HARMONIC_TEMPLATE:
                hb = best_b + h_off
                if hb < 88:
                    sub = val_mag * h_w
                    rem[hb] = max(0.0, rem[hb] - sub)
                    if hb - 1 >= 0:
                        rem[hb - 1] = max(0.0, rem[hb - 1] - sub * 0.4)
                    if hb + 1 < 88:
                        rem[hb + 1] = max(0.0, rem[hb + 1] - sub * 0.4)

        for b, val_mag in picked:
            s_t = float(times[of])
            max_f = min(C_lin.shape[1] - 1, of + int(2.6 * sr / hop))
            e_f = min(of + 3, max_f)
            while e_f < max_f and C_lin[b, e_f] > val_mag * 0.28:
                e_f += 1
            e_t = min(dur, max(s_t + 0.14, float(times[e_f])))
            midi_p = int(b + 21)
            vel = float(np.clip(0.28 + 0.68 * (val_mag ** 0.55), 0.25, 0.95))
            notes.append([round(s_t, 4), round(e_t, 4), midi_p, round(vel, 3)])

    # Deduplicate identical pitch re-triggers within 110ms
    notes.sort(key=lambda n: (n[0], -n[3]))
    clean = []
    last_seen = {}
    for n in notes:
        s_t, e_t, p, vel = n
        if p in last_seen and s_t - last_seen[p] < 0.11:
            continue
        last_seen[p] = s_t
        clean.append(n)

    fin_t = max((n[0] for n in clean if n[0] < dur - 1.2), default=max(0.0, dur - 2.0))
    out_data = {
        "T0": 0.0,
        "DUR": round(dur, 3),
        "FIN": round(float(fin_t), 4),
        "notes": clean,
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f)
    print(f"Transcribed {len(clean)} notes | DUR={out_data['DUR']}s | FIN={out_data['FIN']}s -> {out_json_path}")


if __name__ == "__main__":
    transcribe_piano(sys.argv[1], sys.argv[2])
