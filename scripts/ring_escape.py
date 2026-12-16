#!/usr/bin/env python3
"""
ring_escape.py  破环逃逸解压物理视频（小球真实飞出圆心进黑色缺口峡谷 + 鼓点卡点 + 闷小声/亮大声切换）

真实物理与听觉机制：
  1. 困在中心圆内（r < R_core）：
     - 小球在纯黑圆心内自由弹跳，撞到最内层实体环壁时真实弹性反弹并变色。
     - 此时剩余环数冻结、外圈细环暗蓝平静、背景音乐深度低通（360 Hz）并压低 9 dB（又闷又小声）。
  2. 穿过缺口飞入外侧黑色大峡谷（r >= R_core）：
     - 音乐鼓点到来、小球穿过最内层环的旋转缺口后，**不再贴着环壁**，而是凭真实惯性飞出圆心外 80~200 像素，
       在宽阔的黑色缺口海湾中自由飞行，并与峡谷两侧及外缘的真实实体环壁发生弹性碰撞！
     - 只要小球身处圆心外（逃逸状态），最内层细环就以 ~60 环/秒向内崩塌，在发光白圈外炸出一圈 360° 闪烁星尘
       与日食强光晕；音乐同步抬升 +9 dB 并全频放开（瞬间又大声又通透）。
  3. 撞壁回落圆心 → 重新困住：
     - 小球撞到弯曲收窄的峡谷实体外墙后真实反弹向内，重新飞回圆心（r < R_core）并在圆内弹跳，
       破环立刻暂停、光晕退去、音乐回落 -9 dB 变闷。
  4. 归零终局：
     - 最后几十环缩成纯黑太空中的发光新月，归 0 瞬间全屏微闪 + 360° 星尘冲击波 + 旋转精密刻度同心环。

用法：
  python scripts/ring_escape.py presets/ring-escape-eclipse.json -o preview.mp4 --preview
  python scripts/ring_escape.py presets/ring-escape-eclipse.json -o out.mp4
  python scripts/ring_escape.py presets/ring-escape-eclipse.json -o out.mp4 --audio my_song.mp3

依赖：numpy、scipy、opencv-python、ffmpeg（命令行）
"""
import argparse
import json
import math
import os
import subprocess
import time
import wave

import cv2
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


COLOR_WORLDS = {
    "eclipse": {
        "ring_base": "#667194",
        "ring_outer": "#343B54",
        "ring_flash": "#F6FAFF",
        "corona": "#C4D8FF",
        "bg": "#020306",
        "core": "#070910",
        "ball_palette": ["#35E2FF", "#FF3D8B", "#7CFF4F", "#B65CFF", "#FFE14D", "#4D8BFF", "#FF5733"],
        "rainbow": False,
    },
    "fire": {
        "ring_base": "#D97E2E",
        "ring_outer": "#6E2C0C",
        "ring_flash": "#FFF7D6",
        "corona": "#FFC05C",
        "bg": "#050201",
        "core": "#0A0503",
        "ball_palette": ["#FFF07A", "#FF6B2B", "#3BF5FF", "#FF3B6B", "#A6FF4D"],
        "rainbow": False,
    },
    "rainbow": {
        "ring_base": "#FF5C8A",
        "ring_outer": "#3A5BFF",
        "ring_flash": "#FFFFFF",
        "corona": "#EBF5FF",
        "bg": "#030306",
        "core": "#07070D",
        "ball_palette": ["#FFFFFF", "#35F2FF", "#FFE14D", "#FF4AD8", "#5CFF7A"],
        "rainbow": True,
    },
    "neon": {
        "ring_base": "#25C2FF",
        "ring_outer": "#5A1A91",
        "ring_flash": "#F4FFFF",
        "corona": "#70F2FF",
        "bg": "#020208",
        "core": "#060612",
        "ball_palette": ["#FF2BD6", "#2EF2FF", "#FFE63B", "#52FF7B"],
        "rainbow": False,
    },
    "aurora": {
        "ring_base": "#26C999",
        "ring_outer": "#243B73",
        "ring_flash": "#F0FFF9",
        "corona": "#7CFFD8",
        "bg": "#020507",
        "core": "#060B0F",
        "ball_palette": ["#75FFD2", "#A970FF", "#54C8FF", "#FFE066"],
        "rainbow": False,
    },
    "cosmos": {
        "ring_base": "#8066CC",
        "ring_outer": "#24194A",
        "ring_flash": "#FFF8EB",
        "corona": "#D6BAFF",
        "bg": "#030207",
        "core": "#070512",
        "ball_palette": ["#FFD166", "#5CE1E6", "#FF6B9D", "#9B7CFF"],
        "rainbow": False,
    },
}

DEFAULT = {
    "width": 1080,
    "height": 1920,
    "fps": 60,
    "duration": 38.0,
    "seed": 19,
    "design": "classic_glow",  # classic_glow | wide_bold | rainbow_rings
    "theme": "eclipse",        # eclipse | fire | rainbow | neon | aurora | cosmos
    "rings": {
        "count": 1200,
        "core_radius": 168.0,
        "pitch": 3.0,          # 整数像素间距，无摩尔纹
        "thickness": 1.65,
        "bay_deg": 128.0,      # 外侧宽阔弯月黑峡谷张角（小球飞出圆心后在这里自由飞行弹跳）
        "mouth_deg": 42.0,     # 最内层环入口缺口张角
        "omega": 0.42,         # 整体恒定旋转角速度（弧度/秒）
        "shatter_per_sec": 60.0,
    },
    "ball": {
        "radius": 8.5,
        "gravity": 340.0,      # 轻重力，让球飞出圆心外时轨迹舒展飘逸
        "speed": 580.0,
        "max_bay_r": 365.0,    # 球飞出外侧黑色峡谷时的自由活动外边界（离圆心最远 365px，彻底脱离 168px 环壁！）
        "trail": 14,
    },
    "fx": {
        "corona_gain": 1.05,
        "particles": True,
        "max_particles": 1800,
    },
    "hud": {
        "counter": True,
        "scale": 2.40,
        "color": "#FFFFFF",
    },
    "audio": {
        "on": True,
        "file": None,
        "start_offset": 0.0,
        "beat_sync": True,
        "muffle_hz": 360.0,
        "muffle_db": -9.0,     # 困住期比破圈期低 9 dB（先归一化清晰原曲，绝不二次压缩抹平）
        "attack_ms": 20.0,
        "release_ms": 130.0,
        "bpm": 108.0,
        "lufs": -13.0,
    },
}


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def hex_to_bgr(h):
    h = h.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], dtype=np.float32)


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def hsv_to_bgr_array(h_deg, s, v):
    h = (h_deg % 360.0) / 60.0
    c = v * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = v - c
    z = np.zeros_like(h)
    r = np.select([h < 1, h < 2, h < 3, h < 4, h < 5], [c, x, z, z, x], default=c) + m
    g = np.select([h < 1, h < 2, h < 3, h < 4, h < 5], [x, c, c, x, z], default=z) + m
    b = np.select([h < 1, h < 2, h < 3, h < 4, h < 5], [z, z, x, c, c], default=x) + m
    return np.stack([b, g, r], axis=-1).astype(np.float32) * 255.0


def load_external_audio(path, duration, start_offset=0.0, sr=48000):
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start_offset:.3f}",
        "-i", path,
        "-t", f"{duration:.3f}",
        "-ac", "2", "-ar", str(sr),
        "-f", "f32le", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    pcm = np.frombuffer(res.stdout, dtype=np.float32)
    n_samples = int(round(duration * sr))
    if len(pcm) < 2:
        raise RuntimeError(f"无法读取音频文件或时长为空: {path}")
    stereo = pcm.reshape(-1, 2)
    if len(stereo) < n_samples:
        reps = int(math.ceil(n_samples / len(stereo)))
        stereo = np.tile(stereo, (reps, 1))[:n_samples]
    else:
        stereo = stereo[:n_samples]
    return stereo.astype(np.float32)


def normalize_clear_audio(stereo, target_lufs=-13.0):
    mono = 0.5 * (stereo[:, 0].astype(np.float64) + stereo[:, 1].astype(np.float64))
    rms = math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
    cur_dbfs = 20.0 * math.log10(rms)
    gain = 10.0 ** ((target_lufs - cur_dbfs) / 20.0)
    out = stereo.astype(np.float64) * gain
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = out * (0.94 / peak)
    return out.astype(np.float32)


def generate_lofi_2am_track(duration, bpm=108.0, seed=19, sr=48000):
    rng = np.random.default_rng(seed + 101)
    n = int(round(duration * sr))
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0

    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    chords = [
        [220.00, 261.63, 329.63, 392.00, 493.88],  # Am9
        [174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [130.81, 196.00, 246.94, 329.63, 392.00],  # Cmaj7
        [196.00, 246.94, 293.66, 329.63, 440.00],  # G6add9
    ]
    bass_roots = [55.00, 43.65, 65.41, 49.00]

    n_bars = int(math.ceil(duration / bar_sec)) + 1
    for b in range(n_bars):
        t0 = b * bar_sec
        i0 = int(t0 * sr)
        if i0 >= n:
            break
        i1 = min(n, int((t0 + bar_sec) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        env_pad = np.minimum(lt / 0.14, 1.0) * np.exp(-lt * 0.42)

        notes = chords[b % len(chords)]
        pad_l = np.zeros_like(lt)
        pad_r = np.zeros_like(lt)
        for idx, freq in enumerate(notes):
            detune = 1.0032 if idx % 2 == 0 else 0.9968
            w1 = np.sin(2 * math.pi * freq * lt) + 0.28 * np.sin(2 * math.pi * freq * 2.0 * lt)
            w2 = np.sin(2 * math.pi * freq * detune * lt) + 0.18 * np.sin(2 * math.pi * freq * 3.0 * lt)
            shimmer = 0.10 * np.sin(2 * math.pi * freq * 4.0 * lt) * np.exp(-lt * 1.0)
            pad_l += (w1 * 0.72 + w2 * 0.28 + shimmer) * 0.11
            pad_r += (w2 * 0.72 + w1 * 0.28 + shimmer) * 0.11
        L[i0:i1] += pad_l * env_pad
        R[i0:i1] += pad_r * env_pad

        root = bass_roots[b % len(bass_roots)]
        for sub_off in (0.0, 2.5 * beat_sec):
            si0 = int((t0 + sub_off) * sr)
            if si0 >= n:
                continue
            dur_s = min(beat_sec * 1.9, (n - si0) / sr)
            sn = int(dur_s * sr)
            st = np.arange(sn, dtype=np.float64) / sr
            s_env = np.minimum(st / 0.015, 1.0) * np.exp(-st * 1.35)
            sub = np.sin(2 * math.pi * root * st) + 0.30 * np.sin(2 * math.pi * root * 2.0 * st)
            L[si0:si0 + sn] += sub * s_env * 0.34
            R[si0:si0 + sn] += sub * s_env * 0.34

    n_eighths = int(math.ceil(duration / (beat_sec * 0.5))) + 1
    arp_pattern = [0, 2, 4, 2, 3, 4, 1, 2]
    for e in range(n_eighths):
        te = e * beat_sec * 0.5
        ie0 = int(te * sr)
        if ie0 >= n:
            break
        bar_idx = int(te // bar_sec)
        notes = chords[bar_idx % len(chords)]
        freq = notes[arp_pattern[e % len(arp_pattern)]] * 2.0
        nd = min(int(0.45 * sr), n - ie0)
        at = np.arange(nd, dtype=np.float64) / sr
        a_env = np.minimum(at / 0.004, 1.0) * np.exp(-at * 7.2)
        bell = (
            np.sin(2 * math.pi * freq * at)
            + 0.36 * np.sin(2 * math.pi * freq * 2.0 * at) * np.exp(-at * 10.5)
            + 0.16 * np.sin(2 * math.pi * freq * 3.0 * at) * np.exp(-at * 15.0)
        )
        pan = 0.5 + 0.35 * math.sin(e * 0.85)
        L[ie0:ie0 + nd] += bell * a_env * 0.14 * (1.0 - pan * 0.5)
        R[ie0:ie0 + nd] += bell * a_env * 0.14 * (0.5 + pan * 0.5)

    sos_hp_hat = butter(2, 6500.0, btype="highpass", fs=sr, output="sos")
    sos_bp_sn = butter(2, [900.0, 5200.0], btype="bandpass", fs=sr, output="sos")
    hat_noise_base = sosfiltfilt(sos_hp_hat, rng.standard_normal(int(0.08 * sr)))
    sn_noise_base = sosfiltfilt(sos_bp_sn, rng.standard_normal(int(0.22 * sr)))

    n_beats = int(math.ceil(duration / beat_sec)) + 1
    for bt in range(n_beats):
        tb = bt * beat_sec
        step_in_bar = bt % 4

        kick_times = [tb] if step_in_bar in (0, 2) else []
        if step_in_bar == 1:
            kick_times.append(tb + 0.5 * beat_sec)
        for kt in kick_times:
            ki0 = int(kt * sr)
            if ki0 >= n:
                continue
            kn = min(int(0.26 * sr), n - ki0)
            kt_arr = np.arange(kn, dtype=np.float64) / sr
            f_inst = 46.0 + 125.0 * np.exp(-kt_arr * 36.0)
            phase = 2 * math.pi * np.cumsum(f_inst) / sr
            k_env = np.minimum(kt_arr / 0.002, 1.0) * np.exp(-kt_arr * 12.0)
            click = np.exp(-kt_arr * 140.0) * 0.25
            kick = (np.sin(phase) * k_env + click) * 0.44
            L[ki0:ki0 + kn] += kick
            R[ki0:ki0 + kn] += kick

        if step_in_bar in (1, 3):
            si0 = int(tb * sr)
            if si0 < n:
                sn = min(len(sn_noise_base), n - si0)
                st = np.arange(sn, dtype=np.float64) / sr
                body = np.sin(2 * math.pi * 195.0 * st) * np.exp(-st * 24.0) * 0.22
                snap = sn_noise_base[:sn] * np.exp(-st * 15.0) * 0.34
                L[si0:si0 + sn] += body + snap
                R[si0:si0 + sn] += body + snap * 0.94

        for sub in range(4):
            ht = tb + sub * 0.25 * beat_sec
            hi0 = int(ht * sr)
            if hi0 >= n:
                continue
            hn = min(len(hat_noise_base), n - hi0)
            ht_arr = np.arange(hn, dtype=np.float64) / sr
            vel = 0.16 if sub == 0 else (0.11 if sub == 2 else 0.065)
            hat = hat_noise_base[:hn] * np.exp(-ht_arr * (42.0 if sub != 2 else 28.0)) * vel
            L[hi0:hi0 + hn] += hat * (0.85 if sub % 2 == 0 else 1.1)
            R[hi0:hi0 + hn] += hat * (1.1 if sub % 2 == 0 else 0.85)

    stereo = np.stack([L, R], axis=1)
    stereo = np.tanh(stereo * 1.15)
    return stereo.astype(np.float32)


def detect_musical_escape_plan(stereo, sr=48000, duration=38.0):
    """Detect real musical downbeats and build alternating trapped / escaped windows."""
    mono = 0.5 * (stereo[:, 0].astype(np.float64) + stereo[:, 1].astype(np.float64))
    sos_low = butter(2, [45.0, 210.0], btype="bandpass", fs=sr, output="sos")
    low = sosfiltfilt(sos_low, mono)

    hop = int(sr * 0.02)
    n_frames = len(mono) // hop
    low_e = np.sqrt(np.mean(low[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    novelty = np.maximum(0.0, np.diff(low_e, prepend=low_e[0]))
    if np.max(novelty) > 1e-9:
        novelty /= np.max(novelty)
    peaks, _ = find_peaks(novelty, distance=int(0.42 / 0.02), prominence=0.08)
    beat_grid = peaks * 0.02

    def snap(t_val):
        if len(beat_grid) == 0:
            return t_val
        idx = int(np.argmin(np.abs(beat_grid - t_val)))
        return float(beat_grid[idx]) if abs(beat_grid[idx] - t_val) <= 0.65 else t_val

    end_clear_t = max(8.0, duration - 2.2)
    n_streaks = int(np.clip(round(end_clear_t / 6.8), 4, 8))

    esc_total = end_clear_t * 0.56
    trap_total = end_clear_t - esc_total
    trap_w = np.ones(n_streaks)
    trap_w[0] = 0.85
    if n_streaks >= 3:
        trap_w[1] = 1.25
    trap_durs = trap_total * (trap_w / trap_w.sum())

    esc_w = np.linspace(0.55, 1.75, n_streaks)
    esc_w[-1] *= 1.35
    esc_durs = esc_total * (esc_w / esc_w.sum())

    plan = []
    cur = 0.0
    for i in range(n_streaks):
        t0 = snap(cur + trap_durs[i])
        if plan and t0 < plan[-1][1] + 1.2:
            t0 = plan[-1][1] + 1.2
        t1 = end_clear_t if i == n_streaks - 1 else min(end_clear_t - 1.6, t0 + esc_durs[i])
        if t1 > t0 + 0.6:
            plan.append((float(t0), float(t1)))
        cur = t1
    return plan, end_clear_t


def build_polar_lut(W, H, r_max, a_bins=720):
    cx, cy = W * 0.5, H * 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)
    map_x = ((th + math.pi) / (2.0 * math.pi)) * a_bins + 1.0
    map_y = np.clip(rr, 0.0, r_max - 1.001)
    return map_x.astype(np.float32), map_y.astype(np.float32), rr


class FreeBayRingSim:
    """
    Authentic Ring Escape Physics (matching orig_1p5_4p1_10fps.jpg):
      - The ball flies 100% FREELY in 2D space — NEVER glued to the white inner circle!
      - Inside core (r < core_r): bounces elastically off the solid arc of the innermost ring.
      - Passes through the rotating gap mouth (r >= core_r): shoots WAY OUT into the wide dark
        crescent bay (r = 180..365 px!), visibly bouncing off the rotating bay walls & outer rim
        while the innermost rings shatter continuously at ~60 rings/sec into a 360° stardust halo!
      - When a solid bay wall deflects the ball back across r < core_r into the dark core:
        shattering INSTANTLY freezes, glow fades back to calm midnight blue, music drops -9 dB muffled!
    """

    def __init__(self, cfg, plan, end_clear_t, scale=1.0):
        self.c = cfg
        self.s = s = scale
        self.phys_rng = np.random.default_rng(cfg["seed"])
        self.fx_rng = np.random.default_rng(cfg["seed"] + 777)
        self.W = int(round(cfg["width"] * s))
        self.H = int(round(cfg["height"] * s))
        self.cx = self.W * 0.5
        self.cy = self.H * 0.5
        self.r_max = int(math.ceil(math.hypot(self.cx, self.cy))) + 8

        theme_name = cfg.get("theme", "eclipse")
        self.theme = COLOR_WORLDS.get(theme_name, COLOR_WORLDS["eclipse"])
        self.design = cfg.get("design", "classic_glow")

        R = cfg["rings"]
        self.n_rings = int(R["count"])
        self.core_r = float(R["core_radius"]) * s
        pitch_mult = 1.5 if self.design == "wide_bold" else (1.2 if self.design == "rainbow_rings" else 1.0)
        thick_mult = 1.65 if self.design == "wide_bold" else (1.25 if self.design == "rainbow_rings" else 1.0)
        self.pitch = float(R["pitch"]) * pitch_mult * s
        self.thick = float(R["thickness"]) * thick_mult * s
        self.bay_half = math.radians(float(R["bay_deg"]) * 0.5)
        self.mouth_half = math.radians(float(R["mouth_deg"]) * 0.5)
        self.omega = float(R["omega"])

        self.plan = plan
        self.end_clear_t = end_clear_t
        total_open = sum(b - a for a, b in plan)
        self.shatter_rate = self.n_rings / max(1.0, total_open)

        # Build organic SINGLE WIDE CRESCENT BAY (matching orig_1p5_4p1_10fps.jpg — NOT a dizzy pinwheel!)
        init_rng = np.random.default_rng(cfg["seed"] + 333)
        self.gap_offset = np.zeros(self.n_rings, dtype=np.float64)
        self.gap_half = np.zeros(self.n_rings, dtype=np.float64)
        walk = 0.0
        for i in range(self.n_rings):
            # Gentle organic bay drift + crisp jagged feathered ring tips at the edges
            walk = walk * 0.992 + init_rng.normal(0.0, 0.015)
            feather = 0.14 * math.sin(i * 0.07) + init_rng.normal(0.0, 0.085)
            self.gap_offset[i] = walk + feather
            self.gap_half[i] = float(np.clip(
                self.bay_half + init_rng.normal(0.0, math.radians(10.0)),
                self.bay_half * 0.65,
                self.bay_half * 1.25,
            ))

        self.ring_hue = np.linspace(0.0, 360.0 * 3.0, self.n_rings, dtype=np.float32)

        # Free-flying 2D ball state (relative to center)
        B = cfg["ball"]
        self.ball_r = float(B["radius"]) * s
        self.gravity = float(B["gravity"]) * s
        self.target_speed = float(B["speed"]) * s
        self.max_bay_r = float(B["max_bay_r"]) * s
        self.bx = -25.0 * s
        self.by = 30.0 * s
        self.vx = self.target_speed * 0.72
        self.vy = -self.target_speed * 0.68
        self.ball_trail = []
        self.trail_len = int(B["trail"])
        self.ball_palette = [hex_to_bgr(c) for c in self.theme["ball_palette"]]
        self.ball_col_idx = 0

        self.t = 0.0
        self.rot = -math.pi * 0.35
        self.broken_f = 0.0
        self.broken = 0
        self.state = "inside"   # "inside" (trapped in core) | "bay" (flying freely outside core in dark bay!)
        self.finale_t = None

        self.corona_lvl = 0.0
        self.rim_lvl = 0.0
        self.last_shatter_t = -10.0

        self.max_particles = int(cfg["fx"]["max_particles"])
        self.part_p = np.zeros((0, 2), dtype=np.float32)
        self.part_v = np.zeros((0, 2), dtype=np.float32)
        self.part_life = np.zeros(0, dtype=np.float32)
        self.part_max_life = np.zeros(0, dtype=np.float32)
        self.part_col = np.zeros((0, 3), dtype=np.float32)
        self.part_size = np.zeros(0, dtype=np.float32)

        self.shatter_times = []

        # Renderer LUT & buffers
        self.a_bins = 720
        self.map_x, self.map_y, self.rr_grid = build_polar_lut(self.W, self.H, self.r_max, self.a_bins)
        self.ang_grid = np.linspace(-math.pi, math.pi, self.a_bins, endpoint=False, dtype=np.float32)
        self.polar_buf = np.zeros((self.r_max, self.a_bins + 2, 3), dtype=np.float32)
        self.ring_base_bgr = hex_to_bgr(self.theme["ring_base"])
        self.ring_outer_bgr = hex_to_bgr(self.theme["ring_outer"])
        self.ring_flash_bgr = hex_to_bgr(self.theme["ring_flash"])
        self.corona_bgr = hex_to_bgr(self.theme["corona"])
        self.bg_bgr = hex_to_bgr(self.theme["bg"])
        self.core_bgr = hex_to_bgr(self.theme["core"])
        self.bg_layer = np.empty((self.H, self.W, 3), dtype=np.uint8)
        self.bg_layer[:] = self.bg_bgr.astype(np.uint8)

        # Optional clean modern sans-serif TrueType font via Pillow (no diagonal slash in '0'!)
        self._pil_font = None
        try:
            from PIL import ImageFont
            fsize = max(24, int(round(76 * self.s)))
            for fpath in (
                "C:/Windows/Fonts/segoeuib.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ):
                if os.path.exists(fpath):
                    self._pil_font = ImageFont.truetype(fpath, fsize)
                    break
        except Exception:
            self._pil_font = None

    def _active_window(self, t):
        for idx, (t0, t1) in enumerate(self.plan):
            if t0 <= t <= t1:
                return idx, t0, t1
        return -1, 0.0, 0.0

    def _next_window(self, t):
        for t0, t1 in self.plan:
            if t < t0:
                return t0, t1
        return None

    def _spawn_ring_dust(self, count_rings):
        if not self.c["fx"]["particles"]:
            return
        avail = self.max_particles - len(self.part_p)
        if avail <= 0:
            return
        n_new = min(max(12, count_rings * 14), 48, avail)
        ang = self.fx_rng.uniform(-math.pi, math.pi, n_new)
        rad = self.core_r + self.fx_rng.uniform(0.0, 12.0 * self.s, n_new)
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        spd = self.fx_rng.uniform(35.0, 145.0, n_new) * self.s
        vx = np.cos(ang + self.fx_rng.normal(0.0, 0.25, n_new)) * spd
        vy = np.sin(ang + self.fx_rng.normal(0.0, 0.25, n_new)) * spd
        life = self.fx_rng.uniform(0.32, 0.78, n_new).astype(np.float32)

        bcol = self.ball_palette[self.ball_col_idx % len(self.ball_palette)]
        w_mix = self.fx_rng.uniform(0.75, 1.0, (n_new, 1)).astype(np.float32)
        cols = self.ring_flash_bgr[None, :] * w_mix + bcol[None, :] * (1.0 - w_mix)
        sizes = self.fx_rng.uniform(0.9, 2.0, n_new).astype(np.float32) * self.s

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])
        self.part_size = np.concatenate([self.part_size, sizes])

    def _spawn_finale_shockwave(self):
        n_new = 950
        ang = self.fx_rng.uniform(-math.pi, math.pi, n_new)
        rad = self.core_r + self.fx_rng.uniform(-8.0 * self.s, 22.0 * self.s, n_new)
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        spd = self.fx_rng.uniform(45.0, 340.0, n_new) * self.s
        vx = np.cos(ang) * spd
        vy = np.sin(ang) * spd
        life = self.fx_rng.uniform(1.1, 2.4, n_new).astype(np.float32)
        cols = np.tile(self.ring_flash_bgr[None, :], (n_new, 1)) * self.fx_rng.uniform(0.75, 1.0, (n_new, 1)).astype(np.float32)
        sizes = self.fx_rng.uniform(1.0, 2.4, n_new).astype(np.float32) * self.s

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])
        self.part_size = np.concatenate([self.part_size, sizes])

    def step(self, dt):
        self.t += dt
        self.rot += self.omega * dt
        remaining = self.n_rings - self.broken

        # 1. Pure Newtonian 2D motion (NEVER pulled back onto the ring!)
        self.vy += self.gravity * dt
        self.bx += self.vx * dt
        self.by += self.vy * dt

        dist = math.hypot(self.bx, self.by)
        ball_ang = math.atan2(self.by, self.bx)
        nx = self.bx / max(1e-6, dist)
        ny = self.by / max(1e-6, dist)
        tx, ty = -ny, nx

        win_idx, w_t0, w_t1 = self._active_window(self.t)
        nxt = self._next_window(self.t)
        bay_center = self.rot + self.gap_offset[min(self.broken, self.n_rings - 1)]

        if remaining > 0:
            if self.state == "inside":
                # === TRAPPED INSIDE THE DARK CORE CIRCLE (r < core_r) ===
                # Gently pre-align the bay mouth over 1.3s with smooth speed cap (never whips fast!)
                if nxt is not None and 0.0 < (nxt[0] - self.t) < 1.30:
                    pred_ang = math.atan2(self.by + self.vy * 0.14, self.bx + self.vx * 0.14)
                    err = wrap_pi(pred_ang - bay_center)
                    self.rot += float(np.clip(err * 2.4, -1.1, 1.1)) * dt
                    bay_center = self.rot + self.gap_offset[min(self.broken, self.n_rings - 1)]

                max_in_r = self.core_r - self.ball_r
                if dist >= max_in_r:
                    vr = self.vx * nx + self.vy * ny
                    if win_idx >= 0 and vr > 0:
                        # Only escape when ball is near the bay opening (or gently guide within 1-2 bounces)
                        err = wrap_pi(ball_ang - bay_center)
                        if abs(err) <= self.bay_half * 0.65:
                            self.state = "bay"
                            self.ball_col_idx += 1
                            out_vr = max(vr, self.target_speed * 0.80)
                            vt = self.vx * tx + self.vy * ty
                            self.vx = nx * out_vr + tx * vt * 0.65
                            self.vy = ny * out_vr + ty * vt * 0.65
                        else:
                            # Smoothly steer bay toward ball on the bounce so next bounce exits naturally through mouth
                            self.rot += float(np.clip(err, -0.35, 0.35))
                            self.vx -= 2.0 * vr * nx
                            self.vy -= 2.0 * vr * ny
                            self.ball_col_idx += 1
                            self.bx = nx * (max_in_r - 0.5)
                            self.by = ny * (max_in_r - 0.5)
                    else:
                        # REAL SOLID WALL BOUNCE INSIDE THE CORE!
                        if vr > 0:
                            self.vx -= 2.0 * vr * nx
                            self.vy -= 2.0 * vr * ny
                            kick = self.omega * self.core_r * 0.15 + self.phys_rng.uniform(-55.0, 55.0) * self.s
                            self.vx += tx * kick
                            self.vy += ty * kick
                            self.ball_col_idx += 1
                        self.bx = nx * (max_in_r - 0.5)
                        self.by = ny * (max_in_r - 0.5)

                # Maintain crisp kinetic speed inside core
                spd = math.hypot(self.vx, self.vy)
                if spd > 1e-3:
                    new_spd = spd * 0.92 + self.target_speed * 0.08
                    self.vx *= new_spd / spd
                    self.vy *= new_spd / spd

                # Dim corona & rim cleanly while trapped
                self.corona_lvl *= math.exp(-dt / 0.22)
                self.rim_lvl *= math.exp(-dt / 0.16)

            else:
                # === ESCAPED! BALL FLIES 100% FREELY WAY OUT IN THE WIDE BLACK BAY (r = 180..365 px!) ===
                # Rings shrink inward & shatter at ~60 rings/sec the ENTIRE time the ball is outside the circle!
                rem_t_end = max(0.05, self.end_clear_t - self.t)
                rate = self.shatter_rate
                if win_idx == len(self.plan) - 1:
                    rate = max(rate, remaining / rem_t_end)
                self.broken_f += rate * dt
                if self.t >= self.end_clear_t - dt * 1.5:
                    self.broken_f = float(self.n_rings)
                new_broken = min(self.n_rings, int(round(self.broken_f)))
                delta = new_broken - self.broken
                if delta > 0:
                    self.broken = new_broken
                    self.last_shatter_t = self.t
                    self.shatter_times.append(self.t)
                    self._spawn_ring_dust(delta)

                # Real 2D bouncing inside the wide rotating black bay!
                # Outer wall of the visible bay (~350-380px, or current outermost surviving ring radius!)
                outer_ring_r = self.core_r + remaining * self.pitch
                bay_outer = min(self.max_bay_r, max(self.core_r + 85.0 * self.s, outer_ring_r - 12.0 * self.s))
                bay_half_cur = self.bay_half * 0.78

                # 1) Bounce off the two rotating angular side walls of the black bay!
                ang_off = wrap_pi(ball_ang - bay_center)
                vt = self.vx * tx + self.vy * ty
                vr = self.vx * nx + self.vy * ny
                if abs(ang_off) >= bay_half_cur:
                    sign = 1.0 if ang_off > 0 else -1.0
                    # Real elastic bounce off the jagged angular wall!
                    if vt * sign > 0:
                        vt = -vt * 0.92 + (-sign) * self.omega * dist * 0.6
                        self.vx = nx * vr + tx * vt
                        self.vy = ny * vr + ty * vt
                        self.ball_col_idx += 1
                    clamped_ang = bay_center + sign * (bay_half_cur - 0.015)
                    self.bx = math.cos(clamped_ang) * dist
                    self.by = math.sin(clamped_ang) * dist

                # 2) Bounce off the outer bay ceiling (365 px) -> sends ball soaring cleanly across the open black bay!
                if dist >= bay_outer:
                    if vr > 0:
                        vr = -vr * 0.95
                        # Slight tangential variance so it explores the whole black bay naturally
                        vt += self.phys_rng.uniform(-90.0, 90.0) * self.s
                        self.vx = nx * vr + tx * vt
                        self.vy = ny * vr + ty * vt
                        self.ball_col_idx += 1
                    self.bx = nx * (bay_outer - 1.0)
                    self.by = ny * (bay_outer - 1.0)
                    dist = bay_outer - 1.0

                # 3) Check whether this musical breakout streak is still active or ending!
                is_final_win = (win_idx == len(self.plan) - 1)
                still_open = (win_idx >= 0) and (is_final_win or self.t < w_t1 - 0.18)

                if still_open:
                    # While open: if ball happens to dip down to the glowing inner white ring (core_r),
                    # it bounces cleanly BACK OUT into the dark bay so it keeps flying free outside the circle!
                    if dist <= self.core_r + self.ball_r + 6.0 * self.s and vr < 0:
                        vr = abs(vr) * 0.96 + 80.0 * self.s
                        self.vx = nx * vr + tx * vt
                        self.vy = ny * vr + ty * vt
                        self.ball_col_idx += 1
                        self.bx = nx * (self.core_r + self.ball_r + 7.0 * self.s)
                        self.by = ny * (self.core_r + self.ball_r + 7.0 * self.s)
                else:
                    # Streak ending (not final climax): steer ball naturally back inward through the bay mouth!
                    # (Like hitting a curved closing bay wall that deflects it home!)
                    if vr > -self.target_speed * 0.72:
                        self.vx -= nx * self.target_speed * 4.8 * dt
                        self.vy -= ny * self.target_speed * 4.8 * dt
                    # Pull angularly toward the bay mouth so it visibly enters through the opening!
                    if abs(ang_off) > self.mouth_half * 0.5:
                        self.vx -= tx * math.copysign(self.target_speed * 2.5, ang_off) * dt
                        self.vy -= ty * math.copysign(self.target_speed * 2.5, ang_off) * dt
                    # The exact millisecond the ball crosses back INSIDE core_r -> TRAPPED AGAIN!
                    if dist < self.core_r - self.ball_r - 2.0 * self.s:
                        self.state = "inside"
                        self.ball_col_idx += 1

                # Keep lively free-flight speed in the bay
                spd = math.hypot(self.vx, self.vy)
                want_spd = self.target_speed * 1.12
                if spd > 1e-3:
                    new_spd = spd * 0.94 + want_spd * 0.06
                    self.vx *= new_spd / spd
                    self.vy *= new_spd / spd

                # Swell luminous eclipse corona & bright white inner rim while escaped!
                prog = self.broken / max(1, self.n_rings)
                target_c = min(1.30, 0.72 + 0.48 * prog + (0.20 if is_final_win else 0.0))
                self.corona_lvl += (target_c - self.corona_lvl) * min(1.0, dt * 8.5)
                self.rim_lvl += (1.0 - self.rim_lvl) * min(1.0, dt * 13.0)

            # Check climax at 0!
            if self.broken >= self.n_rings and self.finale_t is None:
                self.finale_t = self.t
                self._spawn_finale_shockwave()
        else:
            # Finale at 0 -> ball coasts away freely into open black space
            self.corona_lvl *= math.exp(-dt / 0.28)
            self.rim_lvl *= math.exp(-dt / 0.50)

        # Update trail & particles
        self.ball_trail.append((float(self.cx + self.bx), float(self.cy + self.by)))
        if len(self.ball_trail) > self.trail_len:
            self.ball_trail.pop(0)

        if len(self.part_p) > 0:
            self.part_p += self.part_v * dt
            self.part_v *= math.exp(-dt * 1.45)
            self.part_life -= dt
            alive = self.part_life > 0
            self.part_p = self.part_p[alive]
            self.part_v = self.part_v[alive]
            self.part_life = self.part_life[alive]
            self.part_max_life = self.part_max_life[alive]
            self.part_col = self.part_col[alive]
            self.part_size = self.part_size[alive]

    def render_frame(self):
        H, W = self.H, self.W
        remaining = self.n_rings - self.broken
        a_bins = self.a_bins

        polar = self.polar_buf
        polar.fill(0.0)

        if remaining > 0:
            r0_int = max(0, int(self.core_r))
            r_vals = np.arange(r0_int, self.r_max, dtype=np.float32)

            rel_idx = (r_vals - self.core_r) / self.pitch
            ring_f = self.broken_f + rel_idx
            ring_i = np.floor(ring_f + 0.5).astype(np.int32)
            dist_to_center = np.abs(ring_f - ring_i) * self.pitch

            half_t = self.thick * 0.5
            aa = max(0.85, 0.95 * self.s)
            ring_alpha = np.clip(1.0 - (dist_to_center - half_t) / aa, 0.0, 1.0)
            valid = (ring_i >= self.broken) & (ring_i < self.n_rings) & (r_vals >= self.core_r)
            ring_alpha *= valid.astype(np.float32)

            valid_rows = np.nonzero(ring_alpha > 0.01)[0]
            if len(valid_rows) > 0:
                rv_idx = ring_i[valid_rows]
                rv_alpha = ring_alpha[valid_rows]
                rv_r = r_vals[valid_rows]

                g_center = (self.rot + self.gap_offset[rv_idx]).astype(np.float32)
                # Smoothly flare from mouth_half at innermost ring to wide crescent bay_half on outer rings!
                depth = np.clip((rv_idx - self.broken) / 22.0, 0.0, 1.0)
                if self.state == "inside":
                    # Narrow/sealed inner mouth while trapped so outer black crescent bay looms right outside!
                    inner_w = self.mouth_half * 0.18
                else:
                    inner_w = self.mouth_half * 0.95
                g_half = (inner_w * (1.0 - depth) + self.gap_half[rv_idx] * depth).astype(np.float32)

                d_ang = (self.ang_grid[None, :] - g_center[:, None] + math.pi) % (2.0 * math.pi) - math.pi
                ang_edge = np.clip((np.abs(d_ang) - g_half[:, None]) / 0.012, 0.0, 1.0)

                r_norm = np.clip((rv_r - self.core_r) / max(1.0, self.r_max - self.core_r), 0.0, 1.0)
                if self.theme["rainbow"] or self.design == "rainbow_rings":
                    row_col = hsv_to_bgr_array(self.ring_hue[rv_idx] + self.t * 24.0, 0.80, 0.90)
                else:
                    row_col = (
                        self.ring_base_bgr[None, :] * (1.0 - r_norm[:, None] * 0.52)
                        + self.ring_outer_bgr[None, :] * (r_norm[:, None] * 0.52)
                    )

                c_lvl = float(self.corona_lvl) * float(self.c["fx"]["corona_gain"])
                if c_lvl > 0.01:
                    spread = (110.0 + 310.0 * min(1.2, c_lvl)) * self.s
                    falloff = np.exp(-(rv_r - self.core_r) / max(1.0, spread))
                    glow_amt = np.clip(falloff * c_lvl * 1.15, 0.0, 1.20)
                    blend_w = np.clip(glow_amt * 0.86, 0.0, 0.96)[:, None]
                    lit_col = row_col * (1.0 - blend_w) + self.ring_flash_bgr[None, :] * blend_w
                    lit_col = np.clip(lit_col + self.corona_bgr[None, :] * (glow_amt[:, None] * 0.35), 0.0, 255.0)
                else:
                    lit_col = row_col

                mask = (rv_alpha[:, None] * ang_edge)[..., None]
                polar[r0_int + valid_rows, 1 : a_bins + 1, :] = lit_col[:, None, :] * mask

            polar[:, 0, :] = polar[:, a_bins, :]
            polar[:, a_bins + 1, :] = polar[:, 1, :]

        polar_u8 = np.clip(polar, 0, 255).astype(np.uint8)
        frame = cv2.remap(
            polar_u8, self.map_x, self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        frame = cv2.add(frame, self.bg_layer)

        # Central dark disk + glowing white eclipse rim while escaped
        core_col = tuple(int(v) for v in self.core_bgr)
        cv2.circle(frame, (int(self.cx), int(self.cy)), int(self.core_r - 1.0 * self.s), core_col, -1, cv2.LINE_AA)

        if remaining > 0 and self.rim_lvl > 0.03:
            rim_col = tuple(int(v) for v in np.clip(self.ring_flash_bgr * min(1.0, self.rim_lvl), 0, 255))
            cv2.circle(
                frame,
                (int(self.cx), int(self.cy)),
                int(self.core_r),
                rim_col,
                max(2, int(round((2.4 + 3.0 * self.rim_lvl) * self.s))),
                cv2.LINE_AA,
            )

        if self.corona_lvl > 0.06:
            small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            bright = np.clip(small.astype(np.float32) - 105.0, 0.0, 255.0)
            blur = cv2.GaussianBlur(bright, (0, 0), sigmaX=7.5 * self.s)
            bloom_full = cv2.resize(blur, (W, H), interpolation=cv2.INTER_LINEAR)
            bloom_gain = float(np.clip(0.24 + 0.54 * min(1.2, self.corona_lvl), 0.20, 0.82))
            frame = np.clip(frame.astype(np.float32) + bloom_full * bloom_gain, 0, 255).astype(np.uint8)

        # Shockwave flash + compass rings at 0
        if self.finale_t is not None:
            dt_fin = self.t - self.finale_t
            if dt_fin < 0.35:
                flash_a = (1.0 - dt_fin / 0.35) ** 2.2 * 0.42
                frame = np.clip(frame.astype(np.float32) + 255.0 * flash_a, 0, 255).astype(np.uint8)
            fin_alpha = float(np.clip(1.0 - max(0.0, dt_fin - 0.8) / 1.5, 0.0, 1.0))
            if fin_alpha > 0.02:
                c_main = tuple(int(v * fin_alpha) for v in (235, 235, 240))
                c_dim = tuple(int(v * fin_alpha * 0.55) for v in (180, 185, 210))
                expand = 1.0 + 0.28 * (1.0 - math.exp(-dt_fin * 3.2))
                r1 = int(self.core_r * (0.95 + 0.12 * (expand - 1.0)))
                r2 = int(self.core_r * 1.18 * expand)
                r3 = int(self.core_r * 1.36 * expand)
                cv2.circle(frame, (int(self.cx), int(self.cy)), r1, c_dim, max(1, int(1.5 * self.s)), cv2.LINE_AA)
                cv2.circle(frame, (int(self.cx), int(self.cy)), r2, c_main, max(1, int(2.0 * self.s)), cv2.LINE_AA)
                cv2.circle(frame, (int(self.cx), int(self.cy)), r3, c_dim, max(1, int(1.2 * self.s)), cv2.LINE_AA)
                n_ticks = 96
                for k in range(n_ticks):
                    a = (2.0 * math.pi * k / n_ticks) + dt_fin * 0.35
                    t_len = (10.0 if k % 4 == 0 else 5.0) * self.s
                    x0 = int(self.cx + math.cos(a) * (r2 - t_len))
                    y0 = int(self.cy + math.sin(a) * (r2 - t_len))
                    x1 = int(self.cx + math.cos(a) * (r2 + t_len * 0.5))
                    y1 = int(self.cy + math.sin(a) * (r2 + t_len * 0.5))
                    cv2.line(frame, (x0, y0), (x1, y1), c_main, 1, cv2.LINE_AA)

        # Additive 360° stardust halo
        if len(self.part_p) > 0:
            ratios = np.clip(self.part_life / np.maximum(1e-4, self.part_max_life), 0.0, 1.0)
            pts = self.part_p.astype(np.int32)
            cols = np.clip(self.part_col * (ratios[:, None] ** 0.7), 0, 255).astype(np.uint8)
            p_layer = np.zeros_like(frame)
            for (px, py), col, psz in zip(pts, cols, self.part_size):
                if 0 <= px < W and 0 <= py < H:
                    pr = max(1, int(round(psz)))
                    cv2.circle(p_layer, (int(px), int(py)), pr, (int(col[0]), int(col[1]), int(col[2])), -1, cv2.LINE_AA)
            frame = cv2.add(frame, p_layer)

        # Glowing ball + comet trail (CLEARLY visible flying way out in the open black bay!)
        if self.finale_t is None or (self.t - self.finale_t) < 0.25:
            b_col = self.ball_palette[self.ball_col_idx % len(self.ball_palette)]
            n_tr = len(self.ball_trail)
            for idx, (tx, ty) in enumerate(self.ball_trail):
                frac = (idx + 1) / max(1, n_tr)
                tr = max(1, int(round(self.ball_r * (0.25 + 0.65 * frac))))
                tc = tuple(int(v) for v in np.clip(b_col * (frac ** 1.8) * 0.85, 0, 255))
                cv2.circle(frame, (int(tx), int(ty)), tr, tc, -1, cv2.LINE_AA)

            bx, by = int(round(self.cx + self.bx)), int(round(self.cy + self.by))
            for mult, alpha_h in ((3.2, 0.26), (1.9, 0.50)):
                hr = max(2, int(round(self.ball_r * mult)))
                x0, y0 = max(0, bx - hr), max(0, by - hr)
                x1, y1 = min(W, bx + hr + 1), min(H, by + hr + 1)
                if x1 > x0 and y1 > y0:
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    d = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2) / max(1.0, hr)
                    g_mask = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
                    roi = frame[y0:y1, x0:x1].astype(np.float32)
                    roi += g_mask[..., None] * b_col[None, None, :] * alpha_h
                    frame[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

            cv2.circle(frame, (bx, by), max(2, int(round(self.ball_r))), tuple(int(v) for v in b_col), -1, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), max(1, int(round(self.ball_r * 0.52))), (255, 255, 255), -1, cv2.LINE_AA)

        # Clean bold sans-serif counter (Apple/modern geometric '0' without slash when Pillow is present)
        if self.c["hud"]["counter"]:
            hud_alpha = 1.0
            if self.finale_t is not None:
                hud_alpha = float(np.clip(1.0 - (self.t - self.finale_t) / 1.4, 0.0, 1.0))
            if hud_alpha > 0.02:
                txt = str(remaining)
                hud_bgr = tuple(int(v * hud_alpha) for v in hex_to_bgr(self.c["hud"]["color"]))
                if self._pil_font is not None:
                    from PIL import Image, ImageDraw
                    # Render only a small centered patch around core -> blazing fast (<0.2ms)!
                    pad = int(self.core_r * 0.95)
                    x0 = max(0, int(self.cx) - pad)
                    y0 = max(0, int(self.cy) - pad)
                    x1 = min(W, int(self.cx) + pad)
                    y1 = min(H, int(self.cy) + pad)
                    roi = Image.fromarray(frame[y0:y1, x0:x1, ::-1])
                    draw = ImageDraw.Draw(roi)
                    bbox = draw.textbbox((0, 0), txt, font=self._pil_font)
                    tw = bbox[2] - bbox[0]
                    th = bbox[3] - bbox[1]
                    tx = (x1 - x0 - tw) * 0.5 - bbox[0]
                    ty = (y1 - y0 - th) * 0.5 - bbox[1]
                    draw.text((tx, ty), txt, font=self._pil_font, fill=(hud_bgr[2], hud_bgr[1], hud_bgr[0]))
                    frame[y0:y1, x0:x1] = np.asarray(roi)[:, :, ::-1]
                else:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    f_scale = float(self.c["hud"]["scale"]) * self.s
                    thick = max(3, int(round(6.2 * self.s)))
                    (tw, th), _ = cv2.getTextSize(txt, font, f_scale, thick)
                    tx = int(round(self.cx - tw * 0.5))
                    ty = int(round(self.cy + th * 0.5))
                    cv2.putText(frame, txt, (tx, ty), font, f_scale, hud_bgr, thick, cv2.LINE_AA)

        return frame


def render_true_dynamic_audio(stereo_clear_norm, shatter_times, finale_t, duration, cfg, out_wav, sr=48000):
    """Exact -9 dB quiet/muffled <-> +9 dB loud/clear switching driven by real shatter timestamps."""
    A = cfg["audio"]
    n = int(round(duration * sr))
    if len(stereo_clear_norm) < n:
        stereo_clear_norm = np.vstack([stereo_clear_norm, np.zeros((n - len(stereo_clear_norm), 2), dtype=np.float32)])
    else:
        stereo_clear_norm = stereo_clear_norm[:n]

    muffle_hz = float(np.clip(A.get("muffle_hz", 360.0), 150.0, 1600.0))
    muffle_db = float(A.get("muffle_db", -9.0))
    muffle_gain = 10.0 ** (muffle_db / 20.0)

    sos_lp = butter(4, muffle_hz, btype="lowpass", fs=sr, output="sos")
    lp_l = sosfiltfilt(sos_lp, stereo_clear_norm[:, 0].astype(np.float64))
    lp_r = sosfiltfilt(sos_lp, stereo_clear_norm[:, 1].astype(np.float64))
    rms_clear = math.sqrt(float(np.mean(stereo_clear_norm.astype(np.float64) ** 2)) + 1e-12)
    rms_lp = math.sqrt(float(np.mean(0.5 * (lp_l ** 2 + lp_r ** 2))) + 1e-12)
    lp_norm = (rms_clear / max(1e-9, rms_lp)) * muffle_gain
    stereo_muffled = np.stack([lp_l, lp_r], axis=1) * lp_norm

    gate = np.zeros(n, dtype=np.float64)
    hold_s = int(0.18 * sr)
    for ts in shatter_times:
        i0 = max(0, int(ts * sr))
        i1 = min(n, i0 + hold_s)
        gate[i0:i1] = 1.0

    step = sr // 1000
    g_ds = gate[: (n // step) * step].reshape(-1, step).max(axis=1)
    env_ds = np.zeros_like(g_ds)
    atk_ds = math.exp(-1.0 / max(1.0, float(A.get("attack_ms", 20.0))))
    rel_ds = math.exp(-1.0 / max(1.0, float(A.get("release_ms", 130.0))))
    cur = 0.0
    for idx, val in enumerate(g_ds):
        c = atk_ds if val > cur else rel_ds
        cur = c * cur + (1.0 - c) * val
        env_ds[idx] = cur
    clarity = np.interp(np.arange(n, dtype=np.float64), np.arange(len(env_ds), dtype=np.float64) * step, env_ds)

    mix = stereo_muffled * (1.0 - clarity[:, None]) + stereo_clear_norm.astype(np.float64) * clarity[:, None]

    if finale_t is not None:
        i_fin = min(n, int((finale_t + 0.15) * sr))
        fade_len = min(int(0.55 * sr), n - i_fin)
        if fade_len > 0:
            mix[i_fin:i_fin + fade_len] *= np.linspace(1.0, 0.0, fade_len)[:, None]
            mix[i_fin + fade_len:] = 0.0
    else:
        fade_n = min(int(0.40 * sr), n)
        mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    mix = np.clip(mix, -0.98, 0.98)
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Ring Escape 破环逃逸物理模拟视频生成器")
    ap.add_argument("preset", help="preset JSON 路径")
    ap.add_argument("-o", "--out", required=True, help="输出 MP4 路径")
    ap.add_argument("--audio", default=None, help="外部音乐文件（mp3/wav/m4a），不传则用内置合成配乐")
    ap.add_argument("--theme", default=None, choices=list(COLOR_WORLDS.keys()), help="覆盖配色主题")
    ap.add_argument("--rings", type=int, default=None, help="覆盖初始环数（如 1200 / 2000）")
    ap.add_argument("--seconds", type=float, default=None, help="覆盖视频时长（秒）")
    ap.add_argument("--preview", action="store_true", help="半分辨率 30fps 快速预览")
    args = ap.parse_args()

    with open(args.preset, encoding="utf-8") as f:
        user_cfg = json.load(f)
    cfg = merge(DEFAULT, user_cfg)

    if args.audio:
        cfg["audio"]["file"] = args.audio
    if args.theme:
        cfg["theme"] = args.theme
    if args.rings:
        cfg["rings"]["count"] = args.rings
    if args.seconds:
        cfg["duration"] = args.seconds

    scale = 0.5 if args.preview else 1.0
    fps = 30 if args.preview else int(cfg["fps"])
    dur = float(cfg["duration"])
    sr = 48000

    t0 = time.time()
    audio_file = cfg["audio"].get("file")
    if cfg["audio"]["on"]:
        if audio_file:
            print(f"加载外部音乐：{audio_file}", flush=True)
            raw_stereo = load_external_audio(audio_file, dur, float(cfg["audio"].get("start_offset", 0.0)), sr=sr)
        else:
            print(f"合成内置 2am 氛围配乐（{cfg['audio'].get('bpm', 108)} BPM）...", flush=True)
            raw_stereo = generate_lofi_2am_track(dur, bpm=float(cfg["audio"].get("bpm", 108.0)), seed=cfg["seed"], sr=sr)
        stereo_clear_norm = normalize_clear_audio(raw_stereo, target_lufs=float(cfg["audio"].get("lufs", -13.0)))
        plan, end_clear_t = detect_musical_escape_plan(stereo_clear_norm, sr=sr, duration=dur)
        print(f"检测到 {len(plan)} 段音乐卡点爆发区间：{[(round(a,1), round(b,1)) for a,b in plan]}", flush=True)
    else:
        stereo_clear_norm = None
        plan, end_clear_t = [(2.0, max(6.0, dur - 2.2))], max(6.0, dur - 2.2)

    sim = FreeBayRingSim(cfg, plan, end_clear_t, scale=scale)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    base = os.path.splitext(out)[0]
    tmpv = base + ".silent.mp4"
    tmpa = base + ".wav"

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{sim.W}x{sim.H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", tmpv,
    ]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    nf = int(round(dur * fps))
    sub = 4
    dt = 1.0 / (fps * sub)
    best_cover = None
    best_score = -1.0

    for f_idx in range(nf):
        for _ in range(sub):
            sim.step(dt)
        frame = sim.render_frame()
        ff.stdin.write(frame.tobytes())

        rem = sim.n_rings - sim.broken
        dist_full = math.hypot(sim.bx, sim.by) / scale
        if sim.state == "bay" and dist_full > 220.0 and sim.n_rings * 0.25 <= rem <= sim.n_rings * 0.85:
            score = sim.corona_lvl + (dist_full / 400.0)
            if score > best_score:
                best_score = score
                best_cover = frame.copy()

        if f_idx == 0 or (f_idx + 1) % (fps * 5) == 0 or f_idx == nf - 1:
            st = "峡谷自由飞" if sim.state == "bay" else "困在圆心内"
            print(
                f"  {sim.t:5.1f}s  [{st}]  剩余环数 {rem:4d}/{sim.n_rings}  球距圆心 {dist_full:5.1f}px  已用 {time.time() - t0:5.1f}s",
                flush=True,
            )

    ff.stdin.close()
    ff.wait()

    if best_cover is not None:
        ok, buf = cv2.imencode(".jpg", best_cover, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            with open(base + "_cover.jpg", "wb") as cf:
                cf.write(buf.tobytes())

    if cfg["audio"]["on"] and stereo_clear_norm is not None:
        render_true_dynamic_audio(stereo_clear_norm, sim.shatter_times, sim.finale_t, dur, cfg, tmpa, sr=sr)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmpv, "-i", tmpa,
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out],
            check=True,
        )
        os.remove(tmpv)
        os.remove(tmpa)
    else:
        os.replace(tmpv, out)

    print(f"完成：{out}（{dur:.1f} 秒，{sim.W}x{sim.H} @{fps}fps，剩余 {sim.n_rings - sim.broken} 环，用时 {time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
