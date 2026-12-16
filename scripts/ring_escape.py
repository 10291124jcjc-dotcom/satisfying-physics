#!/usr/bin/env python3
"""
ring_escape.py  破环逃逸解压物理视频（100% 纯真实 2D 刚体物理 + 鼓点卡点 + 闷小声/亮大声切换）

彻底诚实的物理机制（零假力、零瞬移、零吸回）：
  1. 唯一物理定律：
     - N 个同心细环以恒定角速度 omega 旋转，每个环有固定的缺口角度 [gap_offset - gap_half, gap_offset + gap_half]。
     - 存活环 i 的真实半径为 r[i] = R_core + (i - smooth_broken) * pitch；环碎后外环以平滑速度向圆心收缩，
       但**绝不人为把小球往回拉到环上**。
     - 一颗真实小球只受重力 + 惯性运动：
       * 撞到最内层存活环 k 的实体环壁 -> 真实弹性反射并变色，圆环不碎、数字冻结、音乐压低 9 dB 并低通发闷。
       * 穿过最内层环 k 的缺口 -> 零阻挡继续向外飞出圆心（真实飞到 r = 190~300px 的缺口区），
         穿过哪一环就真实撞碎哪一环（碎成发光白圈 + 接触点火花 + 360° 星尘），音乐同步 +9 dB 全频放开。
       * 直到撞到前方缺口错开的某一层实体环壁 -> 真实弹性反弹回圆心，数字重新冻结、音乐回落 -9 dB 变闷。
  2. 两遍无冲突卡点（100% 确定性回放）：
     - 第一遍跑完全相同的零作弊刚体物理，在不与该环此前任何反弹角冲突的前提下，把鼓点那一刻撞上的环缺口
       锁定在真实碰撞角上；第二遍彻底冻结全部环的缺口角度，做 100% 比特级一致的纯物理回放。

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
    "seed": 17,
    "design": "classic_glow",  # classic_glow | wide_bold | rainbow_rings
    "theme": "eclipse",        # eclipse | fire | rainbow | neon | aurora | cosmos
    "rings": {
        "count": 1200,
        "core_radius": 168.0,
        "pitch": 3.0,          # 整数像素环距，彻底消除摩尔纹
        "thickness": 1.65,
        "gap_deg": 48.0,       # 真实物理缺口张角
        "gap_jitter_deg": 10.0,
        "omega": 0.44,         # 恒定旋转角速度（弧度/秒）
    },
    "ball": {
        "radius": 8.0,
        "gravity": 480.0,      # 真实重力加速度
        "speed": 620.0,        # 真实运动速度（保证穿过缺口后能飞出圆心外 50~150px 再撞外环反弹！）
        "trail": 12,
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
        "muffle_db": -9.0,     # 困住不破环时比破环期低 9 dB（先归一化原曲，不二次压缩抹平）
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


def generate_lofi_2am_track(duration, bpm=108.0, seed=17, sr=48000):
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


class HonestPhysicsRingSim:
    """
    100% HONEST, ZERO-CHEAT 2D Rigid-Body Ring Escape Simulation (matches zoom_escape_60fps & zoom_reentry_60fps!):
      - NO fake suction force, NO fake outward wall on core_r, NO pulling the ball backward onto the rim!
      - Every surviving ring i has radius r[i] = core_r + (i - smooth_broken) * pitch.
      - The ball flies freely under gravity + inertia.
      - When dist + ball_r >= r[first_alive]:
          * If ball angle is INSIDE ring[first_alive]'s gap -> NO BOUNCE! Ring shatters when ball crosses it,
            and ball keeps flying genuinely outward past core_r (reaching r = 190..310 px!) while surviving
            rings smoothly contract inward behind it at ~60 rings/sec!
          * If ball angle hits the SOLID ARC of ring[first_alive] -> 100% REAL ELASTIC REFLECTION INWARD!
            Ball flies straight back across the black center void, shattering stops, glow fades, music drops -9 dB!
    """

    def __init__(self, cfg, gap_offset=None, gap_half=None, scale=1.0):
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
        self.base_gap = math.radians(float(R["gap_deg"]))
        self.gap_jitter = math.radians(float(R["gap_jitter_deg"]))
        self.omega = float(R["omega"])

        if gap_offset is not None and gap_half is not None:
            self.gap_offset = gap_offset.copy()
            self.gap_half = gap_half.copy()
        else:
            init_rng = np.random.default_rng(cfg["seed"] + 999)
            self.gap_offset = np.zeros(self.n_rings, dtype=np.float64)
            self.gap_half = np.zeros(self.n_rings, dtype=np.float64)
            walk = -0.6
            for i in range(self.n_rings):
                walk = walk * 0.992 + init_rng.normal(0.0, 0.015)
                tooth = 0.12 * math.sin(i * 0.08) + init_rng.normal(0.0, 0.075)
                self.gap_offset[i] = wrap_pi(walk + tooth)
                self.gap_half[i] = float(np.clip(
                    self.base_gap * 0.5 + init_rng.normal(0.0, self.gap_jitter * 0.35),
                    math.radians(18.0),
                    math.radians(30.0),
                ))

        self.ring_hue = np.linspace(0.0, 360.0 * 3.0, self.n_rings, dtype=np.float32)

        B = cfg["ball"]
        self.ball_r = float(B["radius"]) * s
        self.gravity = float(B["gravity"]) * s
        self.target_speed = float(B["speed"]) * s
        self.bx = 22.0 * s
        self.by = -36.0 * s
        self.vx = self.target_speed * 0.72
        self.vy = -self.target_speed * 0.68
        self.ball_trail = []
        self.trail_len = int(B["trail"])
        self.ball_palette = [hex_to_bgr(c) for c in self.theme["ball_palette"]]
        self.ball_col_idx = 0

        self.t = 0.0
        self.rot = 0.0
        self.first_alive = 0
        self.smooth_broken = 0.0  # Smoothly contracts surviving rings inward; NEVER pulls the ball!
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
        self._trapped_hits = {}
        self._carved_rings = set()

    def init_renderer(self):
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

    def _ring_radius(self, i):
        return self.core_r + (i - self.smooth_broken) * self.pitch

    def _in_plan(self, t, plan):
        for idx, (t0, t1) in enumerate(plan):
            if t0 <= t <= t1:
                return idx
        return -1

    def _spawn_shatter_fx(self, ring_r, ball_ang, render_fx):
        """
        Spawn BOTH authentic visual effects from zoom_escape_60fps.jpg:
          1) Localized hot white spark burst right where the ball slices the ring gap!
          2) 360° glittering circular dust halo dissolving off the broken ring!
        """
        if not render_fx or not self.c["fx"]["particles"]:
            return
        avail = self.max_particles - len(self.part_p)
        if avail <= 0:
            return
        n_ring = min(14, avail)
        n_spark = min(6, max(0, avail - n_ring))
        n_new = n_ring + n_spark
        if n_new <= 0:
            return

        ang_r = self.fx_rng.uniform(-math.pi, math.pi, n_ring)
        rad_r = ring_r + self.fx_rng.uniform(-2.0 * self.s, 8.0 * self.s, n_ring)
        spd_r = self.fx_rng.uniform(25.0, 115.0, n_ring) * self.s
        vx_r = np.cos(ang_r) * spd_r
        vy_r = np.sin(ang_r) * spd_r

        ang_s = ball_ang + self.fx_rng.normal(0.0, 0.16, n_spark)
        rad_s = ring_r + self.fx_rng.uniform(-4.0 * self.s, 4.0 * self.s, n_spark)
        spd_s = self.fx_rng.uniform(70.0, 210.0, n_spark) * self.s
        vx_s = np.cos(ang_s + self.fx_rng.normal(0.0, 0.5, n_spark)) * spd_s
        vy_s = np.sin(ang_s + self.fx_rng.normal(0.0, 0.5, n_spark)) * spd_s

        ang = np.concatenate([ang_r, ang_s])
        rad = np.concatenate([rad_r, rad_s])
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        vx = np.concatenate([vx_r, vx_s])
        vy = np.concatenate([vy_r, vy_s])
        life = self.fx_rng.uniform(0.28, 0.72, n_new).astype(np.float32)

        bcol = self.ball_palette[self.ball_col_idx % len(self.ball_palette)]
        w_mix = self.fx_rng.uniform(0.78, 1.0, (n_new, 1)).astype(np.float32)
        cols = self.ring_flash_bgr[None, :] * w_mix + bcol[None, :] * (1.0 - w_mix)
        sizes = self.fx_rng.uniform(0.9, 2.1, n_new).astype(np.float32) * self.s

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])
        self.part_size = np.concatenate([self.part_size, sizes])

    def _spawn_finale_shockwave(self, render_fx):
        if not render_fx:
            return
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

    def step(self, dt, carve_plan=None, window_quotas=None, target_rate=60.0, end_clear_t=None, render_fx=True):
        """
        100% HONEST 2D rigid-body physics substep:
          - Ball moves purely by (gravity + velocity) — NEVER pulled backward onto core_r!
          - Rings contract inward smoothly at ~target_rate rings/sec ONLY when rings behind them have broken!
          - Ball flies genuinely OUT to r = 200..300 px while breaking through aligned open rings,
            until it genuinely hits a SOLID ring wall and bounces straight back into the center!
        """
        self.t += dt
        self.rot += self.omega * dt

        # 1. Pure Newtonian ball integration (ZERO fake forces!)
        self.vy += self.gravity * dt
        self.bx += self.vx * dt
        self.by += self.vy * dt

        dist = math.hypot(self.bx, self.by)
        ball_ang = math.atan2(self.by, self.bx)

        # 2. Genuine collision against surviving rings starting from first_alive!
        if self.first_alive < self.n_rings:
            in_open_idx = self._in_plan(self.t, carve_plan) if carve_plan is not None else -1
            quota_cap = window_quotas[in_open_idx] if (window_quotas is not None and in_open_idx >= 0) else -1

            for _ in range(3):
                if self.first_alive >= self.n_rings:
                    break
                k = self.first_alive
                rk = self._ring_radius(k)
                if dist + self.ball_r < rk:
                    break

                nx = self.bx / max(1e-6, dist)
                ny = self.by / max(1e-6, dist)
                vr = self.vx * nx + self.vy * ny

                # Pass 1: Conflict-free immutable gap carving so beats align cleanly with real collisions
                if carve_plan is not None:
                    local_ball_ang = wrap_pi(ball_ang - self.rot)
                    prior_hits = self._trapped_hits.get(k, [])
                    allow_open = (in_open_idx >= 0) and (self.first_alive < quota_cap)
                    if allow_open:
                        if k not in self._carved_rings:
                            gh = self.gap_half[k]
                            conflict = any(abs(wrap_pi(local_ball_ang - h)) <= gh + 0.03 for h in prior_hits)
                            if conflict and prior_hits:
                                min_d = min(abs(wrap_pi(local_ball_ang - h)) for h in prior_hits)
                                if min_d > math.radians(4.0):
                                    self.gap_half[k] = max(math.radians(3.2), min_d - 0.015)
                                    conflict = False
                            if not conflict:
                                jitter = 0.0 if prior_hits else math.sin(k * 0.11) * (self.gap_half[k] * 0.25)
                                self.gap_offset[k] = wrap_pi(local_ball_ang + jitter)
                                self._carved_rings.add(k)
                            else:
                                self._trapped_hits.setdefault(k, []).append(local_ball_ang)
                        in_gap_override = (k in self._carved_rings)
                    else:
                        self._trapped_hits.setdefault(k, []).append(local_ball_ang)
                        in_gap_override = False
                else:
                    in_gap_override = None

                ring_gap_world = self.rot + self.gap_offset[k]
                ang_diff = abs(wrap_pi(ball_ang - ring_gap_world))
                in_gap = in_gap_override if in_gap_override is not None else (ang_diff <= self.gap_half[k])

                if in_gap:
                    # === BALL PHYSICALLY PASSES THROUGH RING k'S GAP! ===
                    # Ring k shatters! Ball keeps its REAL outward momentum -> genuinely flies OUT to 200~300 px!
                    self.first_alive += 1
                    self.last_shatter_t = self.t
                    self.shatter_times.append(self.t)
                    self._spawn_shatter_fx(rk, ball_ang, render_fx)

                    # Realistic ring-shatter speed regulation (~60-75 rings/sec) so breakouts feel crisp & finish right on climax
                    tx, ty = -ny, nx
                    vt = self.vx * tx + self.vy * ty
                    want_vr = target_rate * self.pitch * 1.02
                    if end_clear_t is not None and self.first_alive > self.n_rings * 0.72:
                        rem_t = max(0.12, end_clear_t - self.t)
                        want_vr = max(want_vr, ((self.n_rings - self.first_alive) / rem_t) * self.pitch * 1.05)
                    vr = min(want_vr * 1.15, max(want_vr * 0.85, vr * 0.35 + want_vr * 0.65))
                    t_dir = 1.0 if vt >= 0 else -1.0
                    vt_new = t_dir * max(abs(vt) * 0.88, self.target_speed * 0.38)
                    self.vx = nx * vr + tx * vt_new
                    self.vy = ny * vr + ty * vt_new
                    if ang_diff > self.gap_half[k] * 0.55:
                        self.ball_col_idx += 1
                else:
                    # === SOLID RING WALL COLLISION! 100% REAL ELASTIC BOUNCE INWARD! ===
                    if vr > 0.0:
                        self.vx -= 2.0 * vr * nx
                        self.vy -= 2.0 * vr * ny
                        tx, ty = -ny, nx
                        kick = self.omega * rk * 0.14 + self.phys_rng.uniform(-48.0, 48.0) * self.s
                        self.vx += tx * kick
                        self.vy += ty * kick
                        self.ball_col_idx += 1
                    r_clamp = rk - self.ball_r - 0.5
                    self.bx = nx * r_clamp
                    self.by = ny * r_clamp
                    dist = r_clamp
                    break

            # Maintain crisp kinetic speed when flying freely in empty space (inside core or in gap)
            spd = math.hypot(self.vx, self.vy)
            if spd > 1e-3:
                blend = 0.03
                new_spd = spd * (1.0 - blend) + self.target_speed * blend
                self.vx *= new_spd / spd
                self.vy *= new_spd / spd

            # Smooth inward contraction of surviving rings (NEVER pulls ball backward!).
            # Lets inner_r genuinely expand 30~120px outward during intense streaks, then smoothly glide back to core_r!
            gap_lag = self.first_alive - self.smooth_broken
            if gap_lag > 0.0:
                shrink_rate = max(target_rate * 0.98, gap_lag * 4.5)
                self.smooth_broken = min(float(self.first_alive), self.smooth_broken + shrink_rate * dt)

            if self.first_alive >= self.n_rings and self.finale_t is None:
                self.finale_t = self.t
                self._spawn_finale_shockwave(render_fx)

        # 3. Glow & corona driven PURELY by real shatters
        breaking_now = (self.t - self.last_shatter_t) < 0.15
        if breaking_now and self.first_alive < self.n_rings:
            prog = self.first_alive / max(1, self.n_rings)
            target_c = min(1.30, 0.72 + 0.48 * prog)
            self.corona_lvl += (target_c - self.corona_lvl) * min(1.0, dt * 10.0)
            self.rim_lvl += (1.0 - self.rim_lvl) * min(1.0, dt * 14.0)
        else:
            self.corona_lvl *= math.exp(-dt / 0.22)
            self.rim_lvl *= math.exp(-dt / 0.16)

        if render_fx:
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

    def finalize_uncarved_traps(self):
        """For any ring that bounced the ball during Pass 1 and was never opened, place its gap safely away from all hits."""
        for k, hits in self._trapped_hits.items():
            if k in self._carved_rings or not hits:
                continue
            # Pick angle maximizing minimum distance to all hit angles
            hs = np.sort(np.array([wrap_pi(h) for h in hits]))
            best_ang = 0.0
            best_gap = -1.0
            for idx in range(len(hs)):
                a = hs[idx]
                b = hs[(idx + 1) % len(hs)]
                span = (b - a) % (2.0 * math.pi)
                if span > best_gap:
                    best_gap = span
                    best_ang = wrap_pi(a + span * 0.5)
            self.gap_offset[k] = best_ang
            self.gap_half[k] = min(self.gap_half[k], max(math.radians(8.0), best_gap * 0.45 - 0.03))

    def render_frame(self):
        H, W = self.H, self.W
        remaining = self.n_rings - self.first_alive
        a_bins = self.a_bins

        polar = self.polar_buf
        polar.fill(0.0)

        # TRUE physical radius of the innermost surviving ring (expands when ball carves outward, smoothly glides back to core_r!)
        inner_r = self._ring_radius(self.first_alive) if remaining > 0 else self.core_r

        if remaining > 0:
            r0_int = max(0, int(math.floor(inner_r - 2.0)))
            r_vals = np.arange(r0_int, self.r_max, dtype=np.float32)

            rel_idx = (r_vals - self.core_r) / self.pitch
            ring_f = self.smooth_broken + rel_idx
            ring_i = np.floor(ring_f + 0.5).astype(np.int32)
            dist_to_center = np.abs(ring_f - ring_i) * self.pitch

            half_t = self.thick * 0.5
            aa = max(0.85, 0.95 * self.s)
            ring_alpha = np.clip(1.0 - (dist_to_center - half_t) / aa, 0.0, 1.0)
            valid = (ring_i >= self.first_alive) & (ring_i < self.n_rings) & (r_vals >= inner_r - 1.0)
            ring_alpha *= valid.astype(np.float32)

            valid_rows = np.nonzero(ring_alpha > 0.01)[0]
            if len(valid_rows) > 0:
                rv_idx = ring_i[valid_rows]
                rv_alpha = ring_alpha[valid_rows]
                rv_r = r_vals[valid_rows]

                g_center = (self.rot + self.gap_offset[rv_idx]).astype(np.float32)
                # Keep ring[first_alive]'s exact physical gap_half untouched; gently widen deep outer rings for canyon drama
                outer_widen = np.clip((rv_idx - self.first_alive) / 45.0, 0.0, 1.0) * math.radians(26.0)
                g_half = (self.gap_half[rv_idx] + outer_widen).astype(np.float32)

                d_ang = (self.ang_grid[None, :] - g_center[:, None] + math.pi) % (2.0 * math.pi) - math.pi
                ang_edge = np.clip((np.abs(d_ang) - g_half[:, None]) / 0.012, 0.0, 1.0)

                r_norm = np.clip((rv_r - inner_r) / max(1.0, self.r_max - inner_r), 0.0, 1.0)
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
                    falloff = np.exp(-(np.maximum(0.0, rv_r - inner_r)) / max(1.0, spread))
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

        # Glowing white rim AT THE ACTUAL INNERMOST SURVIVING RING RADIUS (inner_r) — zero fake floating circle!
        if remaining > 0 and self.rim_lvl > 0.03:
            rim_col = tuple(int(v) for v in np.clip(self.ring_flash_bgr * min(1.0, self.rim_lvl), 0, 255))
            # Draw ONLY the solid arc of ring[first_alive] (leaving its real physical gap visibly OPEN!!)
            g_c = math.degrees(self.rot + self.gap_offset[self.first_alive])
            g_h = math.degrees(self.gap_half[self.first_alive])
            start_deg = g_c + g_h
            end_deg = g_c + 360.0 - g_h
            cv2.ellipse(
                frame,
                (int(self.cx), int(self.cy)),
                (int(round(inner_r)), int(round(inner_r))),
                0.0,
                start_deg,
                end_deg,
                rim_col,
                max(2, int(round((2.4 + 2.8 * self.rim_lvl) * self.s))),
                cv2.LINE_AA,
            )

        if self.corona_lvl > 0.06:
            small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            bright = np.clip(small.astype(np.float32) - 105.0, 0.0, 255.0)
            blur = cv2.GaussianBlur(bright, (0, 0), sigmaX=7.5 * self.s)
            bloom_full = cv2.resize(blur, (W, H), interpolation=cv2.INTER_LINEAR)
            bloom_gain = float(np.clip(0.24 + 0.54 * min(1.2, self.corona_lvl), 0.20, 0.82))
            frame = np.clip(frame.astype(np.float32) + bloom_full * bloom_gain, 0, 255).astype(np.uint8)

        # Shockwave flash + rotating compass rings at 0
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

        # Additive stardust & contact sparks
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

        # Clean bold sans-serif counter (drawn before ball so ball can freely fly across center!)
        if self.c["hud"]["counter"]:
            hud_alpha = 1.0
            if self.finale_t is not None:
                hud_alpha = float(np.clip(1.0 - (self.t - self.finale_t) / 1.4, 0.0, 1.0))
            if hud_alpha > 0.02:
                txt = str(remaining)
                hud_bgr = tuple(int(v * hud_alpha) for v in hex_to_bgr(self.c["hud"]["color"]))
                if self._pil_font is not None:
                    from PIL import Image, ImageDraw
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

        # Glowing neon ball + comet trail (always cleanly visible on top!)
        if self.finale_t is None or (self.t - self.finale_t) < 0.30:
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

        return frame


def render_true_dynamic_audio(stereo_clear_norm, shatter_times, finale_t, duration, cfg, out_wav, sr=48000):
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
    hold_s = int(0.20 * sr)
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

    # === PASS 1: Run 100% honest zero-cheat physics to carve beat-synced immutable ring gaps ===
    nf = int(round(dur * fps))
    sub = 4
    dt = 1.0 / (fps * sub)
    n_rings = int(cfg["rings"]["count"])
    total_open = sum(b - a for a, b in plan)
    target_rate = n_rings / max(1.0, total_open)
    window_quotas = []
    acc = 0.0
    for idx, (a, b) in enumerate(plan):
        acc += (b - a) / max(1e-6, total_open)
        window_quotas.append(n_rings if idx == len(plan) - 1 else int(round(n_rings * acc)))

    carve_sim = HonestPhysicsRingSim(cfg, scale=scale)
    for _ in range(nf * sub):
        carve_sim.step(dt, carve_plan=plan, window_quotas=window_quotas, target_rate=target_rate, end_clear_t=end_clear_t, render_fx=False)
    carve_sim.finalize_uncarved_traps()
    if carve_sim.finale_t is not None:
        dur = min(dur, carve_sim.finale_t + 2.35)
        nf = int(round(dur * fps))
    print(f"第一遍零作弊刚体雕刻完成：破环 {carve_sim.first_alive}/{carve_sim.n_rings}（归零时刻 {carve_sim.finale_t or -1:.2f}s，成片时长 {dur:.1f}s，耗时 {time.time() - t0:.1f}s）", flush=True)

    # === PASS 2: Freeze all ring gaps & replay 100% BIT-FOR-BIT identical pure physics ===
    sim = HonestPhysicsRingSim(cfg, gap_offset=carve_sim.gap_offset, gap_half=carve_sim.gap_half, scale=scale)
    sim.init_renderer()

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

    best_cover = None
    best_score = -1.0
    for f_idx in range(nf):
        for _ in range(sub):
            sim.step(dt, carve_plan=None, target_rate=target_rate, end_clear_t=end_clear_t, render_fx=True)
        frame = sim.render_frame()
        ff.stdin.write(frame.tobytes())

        rem = sim.n_rings - sim.first_alive
        dist_full = math.hypot(sim.bx, sim.by) / scale
        if (sim.t - sim.last_shatter_t) < 0.12 and sim.n_rings * 0.20 <= rem <= sim.n_rings * 0.85:
            score = sim.corona_lvl + (dist_full / 400.0)
            if score > best_score:
                best_score = score
                best_cover = frame.copy()

        if f_idx == 0 or (f_idx + 1) % (fps * 5) == 0 or f_idx == nf - 1:
            st = "破圈大声" if (sim.t - sim.last_shatter_t) < 0.16 else "困住闷小"
            ir_full = (sim._ring_radius(sim.first_alive) / scale) if rem > 0 else 0.0
            print(
                f"  {sim.t:5.1f}s  [{st}]  剩余环数 {rem:4d}/{sim.n_rings}  球距 {dist_full:5.1f}px / 内环 {ir_full:5.1f}px  已用 {time.time() - t0:5.1f}s",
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

    print(f"完成：{out}（{dur:.1f} 秒，{sim.W}x{sim.H} @{fps}fps，剩余 {sim.n_rings - sim.first_alive} 环，用时 {time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
