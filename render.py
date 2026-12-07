"""Piano Silk Template Renderer (mood.json driven).

Combines:
- Song-silk minimalist 3-pose emotional illustration (pose1 -> pose2 -> pose3 on musical phrase cues)
- Analytical 2D Curl-Noise stardust particle ribbons (coherent swirling trails driven by Russell VA mood.json)
- Bright ivory-white piano keyboard with warm-gold -> moonlight-white -> ice-blue neon edge bloom bar
- Dual-layer depth snow & filmic Screen-blended atmospheric lighting

Usage:
    python render.py OUT.mp4 F0 F1          -> render frame chunk [F0, F1)
    python render.py PREFIX -p f1 f2 f3     -> render preview stills
"""
import json, math, os, shutil, subprocess, sys
import numpy as np, cv2

D = os.path.dirname(os.path.abspath(__file__)) + '/'
J = json.load(open(D + 'notes.json', encoding='utf-8'))
MOOD = json.load(open(D + 'mood.json', encoding='utf-8'))

res = MOOD.get('scene', {}).get('resolution', [1080, 1920])
W, H, FPS = int(res[0]), int(res[1]), 60

notes = sorted(J['notes'], key=lambda n: n[0])
DUR = float(J['DUR'])
FIN_T = float(J.get('FIN', max(n[0] for n in notes)))
NF = int(DUR * FPS)

KB_H = int(round(H * float(MOOD['keyboard'].get('height_ratio', 0.145))))
KB_Y = H - KB_H

out = sys.argv[1]
if sys.argv[2] == '-p':
    only = set(int(a) for a in sys.argv[3:])
    F0, F1 = 0, max(only) + 1
else:
    only = None
    F0, F1 = int(sys.argv[2]), min(NF, int(sys.argv[3]))


def find_ffmpeg():
    env_ff = os.environ.get('FFMPEG_PATH')
    if env_ff and os.path.isfile(env_ff):
        return env_ff
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and os.path.isfile(ff):
            return ff
    except Exception:
        pass
    return 'ffmpeg'


# ---- 1. Load 3-pose silk illustrations & lock background outside character ROI
def load_pose(filename):
    im = cv2.imread(D + filename)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:KB_Y].astype(np.float32) / 255.0
    return np.clip(im, 0.0, 1.0)


pose_files = MOOD['scene']['poses']
p1_raw = load_pose(pose_files[0])
p2_raw = load_pose(pose_files[1]) if len(pose_files) > 1 and os.path.isfile(D + pose_files[1]) else p1_raw
p3_raw = load_pose(pose_files[2]) if len(pose_files) > 2 and os.path.isfile(D + pose_files[2]) else p2_raw

# Character ROI (normalized in mood.json so both 9:16 and 16:9 scenes stay flicker-free)
roi_n = MOOD['scene'].get('char_roi_norm', [0.315, 0.574, 0.594, 0.792])
RX0, RX1 = int(roi_n[0] * W), int(roi_n[1] * W)
RY0, RY1 = int(roi_n[2] * H), int(roi_n[3] * H)
roi_mask = np.zeros((KB_Y, W), np.float32)
roi_mask[max(0, RY0 + 20):min(KB_Y, RY1 - 20), max(0, RX0 + 20):min(W, RX1 - 20)] = 1.0
roi_mask = cv2.GaussianBlur(roi_mask, (0, 0), 14.0)[:, :, None]

p1 = p1_raw
p2 = p1_raw * (1.0 - roi_mask) + p2_raw * roi_mask
p3 = p1_raw * (1.0 - roi_mask) + p3_raw * roi_mask

LAMP = (int(MOOD['scene']['lamp_xy_norm'][0] * W), int(MOOD['scene']['lamp_xy_norm'][1] * H))
MOON = (int(MOOD['scene']['moon_xy_norm'][0] * W), int(MOOD['scene']['moon_xy_norm'][1] * H))

# ---- 2. Adaptive piano keyboard layout + bright ivory-white keys (reference style)
WHITE_PC = {0, 2, 4, 5, 7, 9, 11}
pitches = [n[2] for n in notes]
LO = max(21, min(pitches) - 5)
while (LO % 12) not in WHITE_PC:
    LO -= 1
HI = min(108, max(pitches) + 5)
while (HI % 12) not in WHITE_PC:
    HI += 1

whites = [p for p in range(LO, HI + 1) if (p % 12) in WHITE_PC]
WW = W / len(whites)
keyx = {}
for i, p in enumerate(whites):
    keyx[p] = (i * WW, (i + 1) * WW, False)
for p in range(LO, HI + 1):
    if p not in keyx:
        l = keyx[p - 1][1]
        keyx[p] = (l - WW * 0.31, l + WW * 0.31, True)
BH = int(KB_H * 0.61)

pal = MOOD['keyboard']['palette_bgr']
C_LEFT = np.array(pal['left_warm'], np.float32) / 255.0
C_MID = np.array(pal['mid_ivory'], np.float32) / 255.0
C_RIGHT = np.array(pal['right_cool'], np.float32) / 255.0

def zone_color(u):
    u = float(np.clip(u, 0.0, 1.0))
    if u < 0.5:
        t = u / 0.5
        return C_LEFT * (1.0 - t) + C_MID * t
    t = (u - 0.5) / 0.5
    return C_MID * (1.0 - t) + C_RIGHT * t

def kc(p):
    return (keyx[p][0] + keyx[p][1]) * 0.5

def col_of_pitch(p):
    return zone_color(kc(p) / float(W))

# Precompute horizontal gradient bar for the iconic warm-gold -> white -> ice-blue keyboard edge glow
xs = np.arange(W, dtype=np.float32)
ux = xs / float(W - 1)
edge_grad = np.zeros((W, 3), np.float32)
left_m = ux < 0.5
t_l = (ux[left_m] / 0.5)[:, None]
t_r = ((ux[~left_m] - 0.5) / 0.5)[:, None]
edge_grad[left_m] = C_LEFT * (1.0 - t_l) + C_MID * t_l
edge_grad[~left_m] = C_MID * (1.0 - t_r) + C_RIGHT * t_r

# Build crisp white-key base ONLY (black keys are composited cleanly ON TOP after white-key highlights
# so pressed white keys NEVER wash out or bleed over adjacent black keys!)
kb_white_base = np.full((KB_H, W, 3), 0.24, np.float32)  # crisp key separator gaps
w_grad = np.linspace(0.56, 0.70, KB_H, dtype=np.float32)[:, None, None]
w_grad *= float(MOOD['keyboard'].get('resting_brightness', 1.0))
w_grad[:12] *= np.linspace(0.84, 1.0, 12, dtype=np.float32)[:, None, None]
w_grad[KB_H - 10:] *= np.linspace(1.0, 0.88, 10, dtype=np.float32)[:, None, None]
for p in whites:
    x0, x1 = int(keyx[p][0]) + 1, max(int(keyx[p][0]) + 2, int(keyx[p][1]) - 1)
    kb_white_base[:, x0:x1] = np.array([0.93, 0.95, 0.97], np.float32) * w_grad

b_grad = np.linspace(0.11, 0.04, BH, dtype=np.float32)[:, None, None]
black_keys_list = [p for p in range(LO, HI + 1) if keyx[p][2]]

# ---- 3. Music envelopes & ADSR
def adsr(n, t):
    s, e, p, a = n
    age = t - s
    if age < 0:
        return 0.0
    if age < 0.025:
        v = age / 0.025
    elif age < 0.22:
        v = 1.0 - 0.38 * (age - 0.025) / 0.195
    else:
        v = 0.62 * math.exp(-(age - 0.22) / (0.85 + 1.4 * a))
    return v * math.exp(-max(0.0, t - e) / 0.95)


T = np.arange(NF, dtype=np.float32) / FPS
onsets = np.array([n[0] for n in notes], dtype=np.float32)

# Precompute smooth musical curves (stateless across parallel chunks)
dens_arr = np.zeros(NF, np.float32)
en_arr = np.zeros(NF, np.float32)
bass_arr = np.zeros(NF, np.float32)
for f_i in range(NF):
    t_i = float(T[f_i])
    dens_arr[f_i] = min(1.0, float(np.sum((onsets <= t_i) & (onsets > t_i - 1.0))) / 8.5)
for n in notes:
    f0 = int(n[0] * FPS)
    for f_i in range(f0, min(NF, f0 + 5 * FPS)):
        v = adsr(n, float(T[f_i])) * n[3]
        en_arr[f_i] += v
        if n[2] < 56:
            bass_arr[f_i] += v

def exp_smooth(arr, alpha, init=None):
    out_a = np.zeros_like(arr)
    cur = float(arr[0]) if init is None else float(init)
    for i in range(len(arr)):
        cur += (float(arr[i]) - cur) * alpha
        out_a[i] = cur
    return out_a

dens_s = exp_smooth(dens_arr, 0.04, init=0.0)
lamp_s = exp_smooth(np.clip(bass_arr * 1.25, 0.0, 1.0), 0.10, init=0.0)
emo_s = exp_smooth(np.clip(en_arr / 2.4, 0.0, 1.0), 0.05, init=0.0)
prog_arr = np.clip(T / max(1e-3, FIN_T), 0.0, 1.0)
push_z = float(MOOD['scene'].get('push_zoom', 0.04))
zoom_s = exp_smooth(1.0 + push_z * (prog_arr ** 1.15) + 0.008 * emo_s, 0.03, init=1.0)

# ---- 4. Analytical 2D Curl Noise vector field (divergenceless swirling stardust ribbons)
def curl_velocity(px, py, t, scale, strength):
    # Multi-octave smooth streamfunction psi(x, y, t); velocity = (dpsi/dy, -dpsi/dx)
    x1 = px * scale + t * 0.35
    y1 = py * scale - t * 0.28
    # Octave 1
    dpsi_dx = (0.75 * np.cos(x1 + 0.7 * np.sin(y1 * 1.15))
               + 0.45 * np.cos(x1 * 2.1 - y1 * 1.4 + t * 0.5) * 2.1)
    dpsi_dy = (-0.75 * np.sin(x1 + 0.7 * np.sin(y1 * 1.15)) * 0.7 * 1.15 * np.cos(y1 * 1.15)
               - 0.45 * np.cos(x1 * 2.1 - y1 * 1.4 + t * 0.5) * 1.4
               + 0.55 * np.cos(y1 * 1.7 + 0.6 * np.cos(x1 * 1.3 - t * 0.4)) * 1.7)
    # Octave 2 (fine silky curl detail)
    x2 = px * (scale * 2.3) - t * 0.55
    y2 = py * (scale * 2.3) + t * 0.42
    dpsi_dx += 0.28 * np.cos(x2 + y2 * 0.9) * 2.3
    dpsi_dy += 0.28 * np.cos(x2 + y2 * 0.9) * 2.07
    return dpsi_dy * strength, -dpsi_dx * strength


# Deterministic particle simulation state (simulated from frame 0 so parallel chunks match 100%)
rng = np.random.default_rng(42)
cd_cfg = MOOD['particles']['curl_stardust']
sn_cfg = MOOD['particles']['snow']

MAX_P = 8000
trail_weights = cd_cfg.get('trail_weights', [1.0, 0.72, 0.52, 0.36, 0.24, 0.14, 0.08])
TRAIL_LEN = len(trail_weights)
px = np.zeros(MAX_P, np.float32)
py = np.zeros(MAX_P, np.float32)
pvx = np.zeros(MAX_P, np.float32)
pvy = np.zeros(MAX_P, np.float32)
page = np.full(MAX_P, 999.0, np.float32)
plife = np.ones(MAX_P, np.float32)
pcol = np.zeros((MAX_P, 3), np.float32)
psize = np.ones(MAX_P, np.float32)
trail_x = np.zeros((TRAIL_LEN, MAX_P), np.float32)
trail_y = np.zeros((TRAIL_LEN, MAX_P), np.float32)
p_head = 0

# Group note spawns by frame index for crisp ribbon clusters
note_frame_map = {}
emit_frames = int(cd_cfg.get('emit_frames', 6))
for n in notes:
    f_on = int(round(n[0] * FPS))
    for df in range(emit_frames):
        note_frame_map.setdefault(f_on + df, []).append((n, df))

# Dual-layer snow
NS_FAR = int(sn_cfg.get('far_count', 220))
NS_NEAR = int(sn_cfg.get('near_count', 32))
sx1 = rng.uniform(0, W, NS_FAR).astype(np.float32)
sy1 = rng.uniform(0, KB_Y, NS_FAR).astype(np.float32)
sd1 = rng.uniform(0.35, 0.95, NS_FAR).astype(np.float32)
sph1 = rng.uniform(0, 6.28, NS_FAR).astype(np.float32)

sx2 = rng.uniform(0, W, NS_NEAR).astype(np.float32)
sy2 = rng.uniform(0, KB_Y, NS_NEAR).astype(np.float32)
sd2 = rng.uniform(0.55, 1.0, NS_NEAR).astype(np.float32)
sph2 = rng.uniform(0, 6.28, NS_NEAR).astype(np.float32)

YY, XX = np.mgrid[0:KB_Y, 0:W].astype(np.float32)
dist = (KB_Y - np.arange(KB_Y, dtype=np.float32))

# Pose transition cues from mood.json
t_pose2 = float(MOOD['scene']['pose_cues_sec']['t_pose2'])
t_pose3 = float(MOOD['scene']['pose_cues_sec']['t_pose3'])
dissolve = max(0.25, float(MOOD['scene']['pose_cues_sec']['dissolve_sec']))
amb_min = float(MOOD['scene'].get('ambient_min', 0.30))
amb_max = float(MOOD['scene'].get('ambient_max', 0.96))
lower_shade = np.float32(MOOD['scene'].get('lower_shade', 0.62))
finale_light = float(MOOD['scene'].get('finale_light', 0.48))
ambient_scale = np.float32(MOOD['scene'].get('ambient_scale', 1.0))
fixture_light = np.float32(MOOD['scene'].get('fixture_light', 1.0))
particle_light_strength = float(MOOD['scene'].get('particle_light_strength', 0.0))
particle_light_radius = float(MOOD['scene'].get('particle_light_radius', 0.06))
light_map_size = (max(1, W // 8), max(1, KB_Y // 8))
light_map_sigma = max(0.5, min(light_map_size) * particle_light_radius)
lamp_glow_bgr = MOOD['scene'].get('lamp_glow_bgr')
lamp_glow_color = np.array([0.62, 0.84, 1.0], np.float32)
if lamp_glow_bgr is not None:
    lamp_glow_color = np.array(lamp_glow_bgr, np.float32) / 255.0
edge_idle_glow = float(MOOD['keyboard'].get('edge_idle_glow', 0.58))
bot_dark = (np.float32(1.0) - lower_shade * np.exp(-dist / np.float32(360.0))).astype(np.float32)

def smooth_blend(a, b, alpha):
    s = float(np.clip(alpha, 0.0, 1.0))
    s = s * s * (3.0 - 2.0 * s)
    return a * (1.0 - s) + b * s


# Precompute static glow bands near keyboard edge (reference warm-gold -> white -> ice-blue bar)
bar_h = 110
by = np.arange(bar_h, dtype=np.float32)[::-1]  # 0 at KB_Y, bar_h-1 upward
bar_core_v = np.exp(-(by / 3.2) ** 2)[:, None, None]
bar_mid_v = np.exp(-by / 18.0)[:, None, None]
bar_wide_v = np.exp(-by / 52.0)[:, None, None]

pipe = None
if only is None:
    pipe = subprocess.Popen(
        [find_ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
         '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
         '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', out],
        stdin=subprocess.PIPE
    )

dt = 1.0 / FPS
spawn_base = int(cd_cfg.get('spawn_per_note', 18))
life_base = float(cd_cfg.get('lifespan_sec', 2.4))
curl_scale = float(cd_cfg.get('curl_scale', 0.0048))
curl_strength = float(cd_cfg.get('curl_strength', 72.0))
up_speed = float(cd_cfg.get('upward_speed', 88.0))
drag = float(cd_cfg.get('drag', 0.968))
glow_int = float(cd_cfg.get('glow_intensity', 0.95))
snow_on = bool(sn_cfg.get('enabled', True))
snow_base_spd = float(sn_cfg.get('base_speed', 0.48))

for f in range(NF):
    t = f * dt

    # ---- Update Curl-Noise stardust particles (always stepped from frame 0 for chunk consistency)
    if f in note_frame_map and cd_cfg.get('enabled', True):
        for (s, e, p, a), df in note_frame_map[f]:
            cnt = max(5, int(round((spawn_base * (0.95 + 1.25 * a)) / 2.2)))
            cx = kc(p)
            c_note = col_of_pitch(p)
            # Tight coherent cluster so particles from same note weave into silky directional ribbons
            idxs = (np.arange(cnt) + p_head) % MAX_P
            p_head = (p_head + cnt) % MAX_P
            sx_init = (cx + rng.normal(0.0, 4.5 + 1.8 * df, cnt)).astype(np.float32)
            sy_init = (KB_Y - 2.0 - rng.uniform(0.0, 12.0, cnt)).astype(np.float32)
            px[idxs] = sx_init
            py[idxs] = sy_init
            trail_x[:, idxs] = sx_init
            trail_y[:, idxs] = sy_init
            pvx[idxs] = rng.normal(0.0, 15.0, cnt).astype(np.float32)
            pvy[idxs] = -(up_speed * (1.45 + 1.20 * a) * rng.uniform(0.85, 1.25, cnt)).astype(np.float32)
            page[idxs] = 0.0
            plife[idxs] = (life_base * (0.90 + 0.65 * a) * rng.uniform(0.82, 1.25, cnt)).astype(np.float32)
            pcol[idxs] = c_note
            psize[idxs] = rng.uniform(0.85, 1.55, cnt).astype(np.float32)

    alive = page < plife
    if np.any(alive):
        ax, ay = px[alive], py[alive]
        # Shift trail history back by 1 step so every particle leaves a curved motion-flow filament
        trail_x[1:, alive] = trail_x[:-1, alive]
        trail_y[1:, alive] = trail_y[:-1, alive]
        trail_x[0, alive] = ax
        trail_y[0, alive] = ay

        cvx, cvy = curl_velocity(ax, ay, t, curl_scale, curl_strength * 2.15 * (0.80 + 0.55 * dens_s[f]))
        eff_drag = 0.987
        pvx[alive] = pvx[alive] * eff_drag + cvx * dt * 3.3
        pvy[alive] = pvy[alive] * eff_drag + (cvy - up_speed * 1.75) * dt * 2.2
        px[alive] = ax + pvx[alive] * dt
        py[alive] = ay + pvy[alive] * dt
        page[alive] += dt

    # ---- Update dual-layer snow
    if snow_on:
        spd = snow_base_spd + 0.95 * dens_s[f]
        sy1 = (sy1 + (0.50 + 1.20 * sd1) * spd) % KB_Y
        sx1 = (sx1 + np.sin(sph1 + t * 0.6) * 0.25 * spd + 0.26 * spd * sd1) % W
        sy2 = (sy2 + (0.95 + 1.55 * sd2) * spd) % KB_Y
        sx2 = (sx2 + np.sin(sph2 + t * 0.45) * 0.42 * spd + 0.38 * spd * sd2) % W

    if f < F0:
        continue
    if f >= F1:
        break
    if only is not None and f not in only:
        continue

    # ---- Select/dissolve 3-pose silk illustration on automatic musical phrase cues
    if t < t_pose2:
        scene_raw = p1
    elif t < t_pose2 + dissolve:
        scene_raw = smooth_blend(p1, p2, (t - t_pose2) / dissolve)
    elif t < t_pose3:
        scene_raw = p2
    elif t < t_pose3 + dissolve:
        scene_raw = smooth_blend(p2, p3, (t - t_pose3) / dissolve)
    else:
        scene_raw = p3

    # Gentle contemplative camera push-in
    M = cv2.getRotationMatrix2D((W * 0.46, KB_Y * 0.72), 0, float(zoom_s[f]))
    img = cv2.warpAffine(scene_raw, M, (W, KB_Y), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lx, ly = M @ np.array([LAMP[0], LAMP[1], 1.0])
    mx, my = M @ np.array([MOON[0], MOON[1], 1.0])
    RLz = np.sqrt((XX - lx) ** 2 + (YY - ly) ** 2)
    RMz = np.sqrt((XX - mx) ** 2 + (YY - my) ** 2)

    # ---- Emotional lighting arc (v1.2.0: deeper midnight-silk contrast so stardust ribbons shine!)
    pr = np.float32(prog_arr[f])
    ambient = np.float32((amb_min * 0.72) + 0.18 * (float(pr) ** 1.1) + 0.06 * float(emo_s[f]))
    lamp_pool = np.exp(-((RLz / np.float32(240.0 + 130.0 * float(pr))) ** 2), dtype=np.float32) * np.float32(0.44 + 0.24 * float(lamp_s[f]) + 0.14 * float(pr))
    moon_pool = np.exp(-((RMz / np.float32(210.0)) ** 2), dtype=np.float32) * np.float32(0.36 + 0.18 * float(pr))

    fin = np.float32(0.0)
    if t > FIN_T:
        ft = t - FIN_T
        rad = np.float32(2200.0 * (1.0 - math.exp(-ft / 0.95)))
        wave = np.clip((rad - RLz) / np.float32(560.0), np.float32(0.0), np.float32(1.0))
        wave = wave * wave * (np.float32(3.0) - np.float32(2.0) * wave)
        fin = wave * np.float32(min(1.0, ft / 0.30) * finale_light)

    light_m = np.clip(
        ambient * ambient_scale + lamp_pool * fixture_light + moon_pool * fixture_light + fin,
        np.float32(0.0), np.float32(0.82),
    ).astype(np.float32)
    base_top = (img ** np.float32(1.18)) * (light_m * bot_dark[:, None])[:, :, None]

    # Subtle warm ceiling-lamp & moon halo
    li = (0.12 + 0.16 * pr + 0.24 * float(lamp_s[f])) + (0.24 * (1.0 - math.exp(-max(0.0, t - FIN_T) / 0.65)) if t > FIN_T else 0.0)
    lamp_glow = (li * (np.exp(-(RLz / 42.0) ** 2) * 0.45 + np.exp(-RLz / 200.0) * 0.18))[:, :, None] * lamp_glow_color
    moon_glow = ((0.10 + 0.14 * pr) * np.exp(-(RMz / 75.0) ** 2))[:, :, None] * np.array([0.75, 0.88, 1.0], np.float32)
    lamp_glow *= fixture_light
    moon_glow *= fixture_light

    # ---- Render Directional Curl-Noise Stardust Ribbons (with curved multi-step motion trails)
    dust_buf = np.zeros((KB_Y, W, 3), np.float32)
    if np.any(alive):
        u_life = np.clip(page[alive] / plife[alive], 0.0, 1.0)
        fade = np.minimum(1.0, u_life / 0.07) * ((1.0 - u_life) ** 1.32) * psize[alive] * (glow_int * 1.48)
        base_fc = pcol[alive] * fade[:, None]

        # Draw curved filament trail across TRAIL_LEN historical points + interpolated midpoints
        tx_all = trail_x[:, alive]
        ty_all = trail_y[:, alive]
        for step_i, tw in enumerate(trail_weights):
            xs_t = tx_all[step_i]
            ys_t = ty_all[step_i]
            inb = (xs_t >= 2) & (xs_t < W - 2) & (ys_t >= 2) & (ys_t < KB_Y - 2)
            ix = xs_t[inb].astype(np.int32)
            iy = ys_t[inb].astype(np.int32)
            fc = base_fc[inb] * tw
            np.add.at(dust_buf, (iy, ix), fc * 1.35)
            if step_i <= 2:
                np.add.at(dust_buf, (iy - 1, ix), fc * 0.35)
                np.add.at(dust_buf, (iy + 1, ix), fc * 0.35)
                np.add.at(dust_buf, (iy, ix - 1), fc * 0.35)
                np.add.at(dust_buf, (iy, ix + 1), fc * 0.35)
            # Interpolate midpoint between step_i and step_i+1 so fast ribbons form continuous silk threads
            if step_i + 1 < TRAIL_LEN:
                mx_t = 0.5 * (xs_t + tx_all[step_i + 1])
                my_t = 0.5 * (ys_t + ty_all[step_i + 1])
                inm = (mx_t >= 2) & (mx_t < W - 2) & (my_t >= 2) & (my_t < KB_Y - 2)
                np.add.at(dust_buf, (my_t[inm].astype(np.int32), mx_t[inm].astype(np.int32)), base_fc[inm] * (tw * 0.85))

    dust_bloom = cv2.GaussianBlur(dust_buf, (0, 0), 2.0) * 0.90 + cv2.GaussianBlur(dust_buf, (0, 0), 6.5) * 0.55
    dust_layer = dust_buf * 0.72 + dust_bloom

    if particle_light_strength > 0.0 and np.any(alive):
        # Illuminate the painting with a coarse light map from the same pixels that emit the dust glow.
        light_map = cv2.resize(dust_buf, light_map_size, interpolation=cv2.INTER_AREA)
        light_map = cv2.GaussianBlur(light_map, (0, 0), light_map_sigma, borderType=cv2.BORDER_CONSTANT)
        # The area average dilutes subpixel emitters. Restore their intensity and roll off dense overlaps.
        light_map *= np.float32(particle_light_strength * 256.0)
        light_map /= 1.0 + 1.5 * light_map
        reflected = cv2.resize(light_map, (W, KB_Y), interpolation=cv2.INTER_LINEAR)
        reflected *= img
        base_top += reflected

    # ---- Dual-layer snow
    snow_layer = np.zeros((KB_Y, W, 3), np.float32)
    if snow_on:
        s1 = np.zeros((KB_Y, W), np.float32)
        s1[sy1.astype(np.int32), sx1.astype(np.int32)] = sd1
        s1 = cv2.GaussianBlur(s1, (0, 0), 1.15) * 6.5
        s2 = np.zeros((KB_Y, W), np.float32)
        s2[sy2.astype(np.int32), sx2.astype(np.int32)] = sd2
        s2 = cv2.GaussianBlur(s2, (0, 0), 2.7) * 12.0
        svis = np.clip(light_m * 0.95 + 0.12, 0.0, 1.0)
        snow_layer = ((s1 * 0.70 + s2 * 0.40) * svis)[:, :, None] * np.array([0.98, 0.96, 0.94], np.float32)

    # ---- Active piano key states & local edge-bar boost
    act = {}
    edge_boost = np.zeros(W, np.float32)
    for n in notes:
        if t < n[0] or t - n[0] > 4.5:
            continue
        v = adsr(n, t)
        if v > 0.01:
            p_k, a_k = n[2], n[3]
            strength_k = v * (0.48 + 0.62 * a_k)
            if strength_k > act.get(p_k, 0.0):
                act[p_k] = strength_k
            edge_boost += strength_k * np.exp(-((xs - kc(p_k)) / 26.0) ** 2)

    # ---- Iconic warm-gold -> white -> ice-blue glowing neon bar right above keyboard
    # Keep the seam subdued between notes and brighten it locally over struck keys.
    bar_boost = (edge_idle_glow + np.clip(edge_boost, 0.0, 1.8) * 1.15)[None, :, None]
    bar_rgb = edge_grad[None, :, :]
    bar_glow = (bar_core_v * 1.40 + bar_mid_v * 0.72 + bar_wide_v * 0.30) * bar_rgb * bar_boost

    # Combine top scene with soft Filmic Screen blend (never clips to dead white)
    add_all = np.clip(dust_layer + snow_layer + lamp_glow + moon_glow, 0.0, 2.2)
    add_soft = add_all / (1.0 + 0.38 * add_all)
    top = 1.0 - (1.0 - np.clip(base_top, 0.0, 1.0)) * (1.0 - np.clip(add_soft, 0.0, 1.0))
    bar_soft = bar_glow / (1.0 + 0.35 * bar_glow)
    top[KB_Y - bar_h:KB_Y] = 1.0 - (1.0 - top[KB_Y - bar_h:KB_Y]) * (1.0 - np.clip(bar_soft, 0.0, 1.0))

    # ---- Render razor-sharp piano keyboard (unified clean press glow on keys; color distinction lives ABOVE in edge bar & stardust!)
    kb = kb_white_base.copy()
    KEY_PRESS_WHITE = np.array([0.96, 0.98, 1.00], np.float32)  # crisp unified moonlight-ivory glow
    KEY_PRESS_BLACK = np.array([0.78, 0.86, 0.94], np.float32)  # crisp unified cool-silver highlight

    # 1. White keys (unified luminous white-ivory highlight, zero mismatched yellow/blue patches on keys)
    for p in whites:
        v = act.get(p, 0.0)
        if v > 0.01:
            x0, x1 = int(keyx[p][0]) + 1, max(int(keyx[p][0]) + 2, int(keyx[p][1]) - 1)
            amt = min(1.0, v * 1.15)
            lum_g = np.linspace(1.02, 0.92, KB_H, dtype=np.float32)[:, None, None]
            pressed_col = np.clip(KEY_PRESS_WHITE * lum_g, 0.0, 1.0)
            kb[:, x0:x1] = kb[:, x0:x1] * (1.0 - amt * 0.95) + pressed_col * (amt * 0.98)

    # 2. ALL black keys drawn cleanly ON TOP with 1px crisp dark border
    for p in black_keys_list:
        x0, x1 = max(0, int(keyx[p][0])), min(W, int(keyx[p][1]))
        v = act.get(p, 0.0)
        if x0 > 0:
            kb[:BH + 1, x0 - 1:x0] *= 0.55
        if x1 < W:
            kb[:BH + 1, x1:x1 + 1] *= 0.55
        if BH < KB_H:
            kb[BH:BH + 2, x0:x1] *= 0.60

        if v > 0.01:
            amt = min(1.0, v * 1.15)
            lum_b = np.linspace(1.02, 0.72, BH, dtype=np.float32)[:, None, None]
            pressed_b = np.clip(KEY_PRESS_BLACK * lum_b, 0.0, 1.0)
            base_b = np.array([0.95, 0.95, 0.98], np.float32) * b_grad
            kb[:BH, x0:x1] = base_b * (1.0 - amt * 0.92) + pressed_b * (amt * 0.96)
        else:
            kb[:BH, x0:x1] = np.array([0.95, 0.95, 0.98], np.float32) * b_grad
            if x1 - x0 >= 6:
                kb[3:BH - 10, x0 + 2:x0 + 4] = 0.20
                kb[BH - 11:BH - 7, x0 + 2:x1 - 2] = 0.16

    # Crisp 2px bright neon seam line right at the top edge (cleanly separated from keys)
    kb[:2] = np.clip(edge_grad[None, :, :] * np.clip(bar_boost, 0.65, 1.35), 0.0, 1.0)

    frame = np.empty((H, W, 3), np.float32)
    frame[:KB_Y] = top
    frame[KB_Y:] = kb

    # Gentle fade in/out
    kf = min(1.0, t / 0.35) * min(1.0, (DUR - t) / 0.9)
    b = (np.clip(frame * kf, 0.0, 1.0) * 255).astype(np.uint8)
    if pipe:
        pipe.stdin.write(b.tobytes())
        if f % 120 == 0:
            print('frame', f, flush=True)
    else:
        cv2.imwrite(f'{out}_{f:04d}.jpg', b)

if pipe:
    pipe.stdin.close()
    pipe.wait()
    print('DONE', pipe.returncode)
