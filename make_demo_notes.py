"""Generate a 100% Public-Domain demo notes.json (J.S. Bach — Prelude in C Major, BWV 846 excerpt).

Allows anyone (or any external AI Agent) to test analyze_mood.py and render.py
immediately after git clone, with zero audio files required.

Usage:
    python make_demo_notes.py [notes.json]
"""
import json, os, sys

# First 8 measures of Bach BWV 846 (Public Domain, 1722), each measure = 5-note arpeggio chord
# Format: (bass1, bass2, mid, high1, high2) in MIDI pitches
MEASURES = [
    (60, 64, 67, 72, 76),  # C major
    (60, 62, 69, 74, 77),  # D minor7 / C
    (59, 62, 67, 74, 77),  # G7 / B
    (60, 64, 67, 72, 76),  # C major
    (60, 64, 69, 76, 81),  # A minor / C
    (60, 62, 66, 69, 74),  # D7 / C
    (59, 62, 67, 74, 79),  # G / B
    (59, 60, 64, 67, 72),  # Cmaj7 / B
]


def build_demo_notes(out_path):
    notes = []
    step = 0.175  # flowing legato tempo (~86 BPM sixteenth notes)
    t = 0.25
    for m_idx, chord in enumerate(MEASURES):
        b1, b2, m1, h1, h2 = chord
        # Standard Bach BWV 846 pattern (repeated twice per measure)
        pattern = [b1, b2, m1, h1, h2, m1, h1, h2]
        for rep in range(2):
            for k, p in enumerate(pattern):
                # Expressive phrasing: bass notes sustain longer, upper melody swells gently
                if k == 0:
                    dur, vel = step * 7.2, 0.58 + 0.03 * (m_idx % 4)
                elif k == 1:
                    dur, vel = step * 6.2, 0.48
                elif k in (4, 7):
                    dur, vel = step * 2.4, 0.62 + 0.04 * rep
                else:
                    dur, vel = step * 2.0, 0.44 + 0.02 * k
                notes.append([round(t, 4), round(t + dur, 4), int(p), round(min(0.88, vel), 3)])
                t += step
    # Final resolving C major chord
    fin_t = round(t, 4)
    for p, vel in [(48, 0.68), (60, 0.62), (64, 0.58), (67, 0.60), (72, 0.66)]:
        notes.append([fin_t, round(fin_t + 2.4, 4), p, vel])

    data = {
        "T0": 0.0,
        "DUR": round(fin_t + 2.6, 2),
        "FIN": fin_t,
        "notes": notes,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Generated Public-Domain Bach BWV 846 demo: {len(notes)} notes | DUR={data['DUR']}s | FIN={data['FIN']}s -> {out_path}")


if __name__ == "__main__":
    D = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "notes.json")
    build_demo_notes(out)
