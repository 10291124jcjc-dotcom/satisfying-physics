#!/usr/bin/env python3
"""
ring_escape.py  破环逃逸解压物理视频（纯代码，支持拖入任意歌曲或内置合成配乐）

真实物理与听觉机制（完整还原）：
  1. 困在中心（蓄力闷音期）：小球在纯黑圆心内高速弹跳，每次碰壁变色；此时剩余环数冻结、外圈细环呈冷静暗蓝、
     背景音乐被强低通滤波捂住发闷（水下/隔墙听感）。
  2. 冲出缺口（破圈清晰期）：小球钻出旋转缺口飞入外侧黑色峡谷并沿峡谷滑行，此时 2000 层旋转同心环以每秒
     60 环的速度向内崩塌，每碎一环都在发光白圈外炸出一圈 360° 闪烁星尘，画面泛起日食强光晕，音乐瞬间彻底放开
     变得通透清晰（持续 2~6 秒，对齐歌曲高潮/鼓点）。
  3. 回落重困 → 再次逃逸：峡谷收窄将球弹回圆心，数字重新冻结、光晕退去、音乐再度变闷，循环拉满完播张力。
  4. 归零终局：最后数十环缩成纯黑太空中的发光新月，归零瞬间全屏微闪并炸开同心星尘冲击波与精密刻度环。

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
    "seed": 11,
    "design": "classic_glow",  # classic_glow | wide_bold | rainbow_rings
    "theme": "eclipse",        # eclipse | fire | rainbow | neon | aurora | cosmos
    "rings": {
        "count": 1200,         # 按 60 环/秒 真实破环速率，38 秒含多段蓄力与爆发刚好从 1200 归零到 0（60 秒可设 2000）
        "core_radius": 168.0,
        "pitch": 3.0,          # 整数像素间距，彻底消除摩尔纹条带
        "thickness": 1.65,
        "gap_deg": 118.0,      # 宽阔弯月黑峡谷，小球真正飞出圆心在峡谷内冲刺
        "gap_jitter_deg": 24.0,
        "omega": 0.46,
        "shatter_per_sec": 60.0,
    },
    "ball": {
        "radius": 8.0,
        "gravity": 920.0,
        "speed": 620.0,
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
        "file": None,          # 外部歌曲路径（mp3/wav/m4a），None 时使用内置 2am 氛围合成配乐
        "start_offset": 0.0,
        "beat_sync": True,
        "muffle_hz": 360.0,    # 困在圆心时的深度低通截止频率（Hz）
        "muffle_gain": 0.62,   # 闷音期响度系数
        "attack_ms": 22.0,     # 冲出缺口瞬间声音放开时间
        "release_ms": 140.0,   # 回落圆心瞬间重新变闷时间
        "sfx_gain": 0.14,      # 极轻晶莹碎环与终局余韵
        "bpm": 108.0,
        "lufs": -14.0,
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
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / peak * 0.90
    return stereo.astype(np.float32)


def generate_lofi_2am_track(duration, bpm=108.0, seed=11, sr=48000):
    """Lush 2am emotional synth / lo-fi beat crafted for dramatic muffled<->clear contrast."""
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

    # Sparkling crystalline top-end bell arpeggio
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

    # Punchy lo-fi drums + sparkling 16th hats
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
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / peak * 0.90
    return stereo.astype(np.float32)


def detect_escape_windows(stereo, sr=48000, duration=38.0, n_rings=1200, shatter_rate=60.0):
    """
    Build authentic LONG-BREATHING escape windows (like the 28.66M original):
      - 1.8~3.2s trapped inside (100% muffled, counter frozen!)
      - 2.0~5.5s escaped outside in the dark canyon (100% crystal clear, shredding ~60 rings/sec!)
      - Final long climax streak straight to 0, leaving ~2.2s for the shockwave finale!
    Aligns each escape onset cleanly to the strongest nearby musical beat/drop.
    """
    mono = 0.5 * (stereo[:, 0].astype(np.float64) + stereo[:, 1].astype(np.float64))
    sos_low = butter(2, [45.0, 220.0], btype="bandpass", fs=sr, output="sos")
    low = sosfiltfilt(sos_low, mono)

    hop = int(sr * 0.02)
    n_frames = len(mono) // hop
    low_e = np.sqrt(np.mean(low[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    novelty = np.maximum(0.0, np.diff(low_e, prepend=low_e[0]))
    if np.max(novelty) > 1e-9:
        novelty /= np.max(novelty)
    peaks, _ = find_peaks(novelty, distance=int(0.45 / 0.02), prominence=0.08)
    beat_grid = peaks * 0.02

    def snap_to_beat(t_target):
        if len(beat_grid) == 0:
            return t_target
        idx = int(np.argmin(np.abs(beat_grid - t_target)))
        if abs(beat_grid[idx] - t_target) <= 0.65:
            return float(beat_grid[idx])
        return t_target

    finale_hold = 2.2
    end_clear_t = max(8.0, duration - finale_hold)
    total_escape_sec = n_rings / max(15.0, shatter_rate)

    # Ensure there is always enough trapped tension time (at least 32% of pre-finale duration)
    max_escape_sec = end_clear_t * 0.64
    actual_rate = shatter_rate
    if total_escape_sec > max_escape_sec:
        actual_rate = n_rings / max_escape_sec
        total_escape_sec = max_escape_sec

    trapped_total = end_clear_t - total_escape_sec
    # Decide number of distinct escape streaks (~4-6 for 35-45s, ~7-9 for 60s)
    n_streaks = int(np.clip(round(end_clear_t / 6.8), 4, 9))

    # Allocate trapped durations (starts with crisp ~2.0s intro tension like original!)
    trap_weights = np.ones(n_streaks, dtype=np.float64)
    trap_weights[0] = 0.85
    if n_streaks >= 3:
        trap_weights[1] = 1.25
        trap_weights[-1] = 0.75
    trap_durs = trapped_total * (trap_weights / trap_weights.sum())

    # Allocate escape streak durations (short tease first, long exhilarating climax last!)
    esc_weights = np.linspace(0.55, 1.75, n_streaks)
    esc_weights[-1] *= 1.35
    esc_durs = total_escape_sec * (esc_weights / esc_weights.sum())

    windows = []
    cur_t = 0.0
    for i in range(n_streaks):
        t_start = cur_t + trap_durs[i]
        if i < n_streaks - 1:
            t_start_snapped = snap_to_beat(t_start)
            # Keep safe gap from previous window
            if windows and t_start_snapped < windows[-1][1] + 1.1:
                t_start_snapped = windows[-1][1] + 1.1
        else:
            t_start_snapped = snap_to_beat(t_start)
            if windows and t_start_snapped < windows[-1][1] + 1.0:
                t_start_snapped = windows[-1][1] + 1.0
        t_end = end_clear_t if i == n_streaks - 1 else min(end_clear_t - 1.5, t_start_snapped + esc_durs[i])
        if t_end > t_start_snapped + 0.5:
            windows.append((float(t_start_snapped), float(t_end)))
        cur_t = t_end

    # Recompute exact shatter rate so the sum of escape window durations hits EXACTLY n_rings at end_clear_t!
    sum_esc = sum(b - a for a, b in windows)
    exact_rate = n_rings / max(0.5, sum_esc)
    return windows, exact_rate, end_clear_t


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


class RingEscapeSim:
    def __init__(self, cfg, escape_windows, shatter_rate, end_clear_t, scale=1.0):
        self.c = cfg
        self.s = s = scale
        self.rng = np.random.default_rng(cfg["seed"])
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

        # Exact crisp integer-friendly pitch on full res -> ZERO moiré banding!
        pitch_mult = 1.5 if self.design == "wide_bold" else (1.2 if self.design == "rainbow_rings" else 1.0)
        thick_mult = 1.65 if self.design == "wide_bold" else (1.25 if self.design == "rainbow_rings" else 1.0)
        self.pitch = float(R["pitch"]) * pitch_mult * s
        self.thick = float(R["thickness"]) * thick_mult * s
        self.base_gap = math.radians(float(R["gap_deg"]))
        self.gap_jitter = math.radians(float(R["gap_jitter_deg"]))
        self.omega_base = float(R["omega"])

        self.escape_windows = escape_windows
        self.shatter_rate = shatter_rate
        self.end_clear_t = end_clear_t

        # Precompute per-ring organic curved canyon angles (smooth sweeping spiral + crisp jagged teeth)
        self.gap_offset = np.zeros(self.n_rings, dtype=np.float64)
        self.gap_half = np.zeros(self.n_rings, dtype=np.float64)
        self.ring_hue = np.linspace(0.0, 360.0 * 3.0, self.n_rings, dtype=np.float32)

        walk = 0.0
        for i in range(self.n_rings):
            # Sweeping crescent canyon + crisp stepped teeth at the gap edges
            walk += 0.0085 * math.sin(i * 0.012) + self.rng.normal(0.0, 0.011)
            tooth = 0.16 * math.sin(i * 0.08) + self.rng.normal(0.0, 0.095)
            self.gap_offset[i] = walk + tooth
            self.gap_half[i] = np.clip(
                self.base_gap * 0.5 + self.rng.normal(0.0, self.gap_jitter * 0.42),
                math.radians(38.0),
                math.radians(82.0),
            )

        # Simulation state
        self.t = 0.0
        self.rot = -math.pi * 0.35
        self.broken_f = 0.0
        self.broken = 0
        self.is_escaped = False
        self.finale_t = None

        # Ball physics state
        B = cfg["ball"]
        self.ball_r = float(B["radius"]) * s
        self.gravity = float(B["gravity"]) * s
        self.target_speed = float(B["speed"]) * s
        self.ball_pos = np.array([self.cx + 28.0 * s, self.cy + 42.0 * s], dtype=np.float64)
        self.ball_vel = np.array([self.target_speed * 0.65, -self.target_speed * 0.75], dtype=np.float64)
        self.ball_trail = []
        self.trail_len = int(B["trail"])
        self.ball_palette = [hex_to_bgr(c) for c in self.theme["ball_palette"]]
        self.ball_col_idx = 0

        # Outside-canyon surfing state (when ball escapes past R_core into the black gap!)
        self.canyon_r = self.core_r + 58.0 * s
        self.canyon_ang = 0.0
        self.canyon_ang_vel = 0.0

        # Corona & Rim Glow (smoothly swells during escape streaks, completely fades when trapped!)
        self.corona_lvl = 0.0
        self.rim_lvl = 0.0

        # Glittering 360° ring-shatter stardust + shockwave finale particles
        self.max_particles = int(cfg["fx"]["max_particles"])
        self.part_p = np.zeros((0, 2), dtype=np.float32)
        self.part_v = np.zeros((0, 2), dtype=np.float32)
        self.part_life = np.zeros(0, dtype=np.float32)
        self.part_max_life = np.zeros(0, dtype=np.float32)
        self.part_col = np.zeros((0, 3), dtype=np.float32)
        self.part_size = np.zeros(0, dtype=np.float32)

        # Audio logs
        self.escape_gate_log = []  # (t, is_escaped_or_finale_float)
        self.shatter_events = []   # (t, count)

        # Polar LUT & preallocated buffers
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

    def _in_escape_window(self, t):
        for t0, t1 in self.escape_windows:
            if t0 <= t <= t1:
                return (t0, t1)
        return None

    def _next_escape_window(self, t):
        for t0, t1 in self.escape_windows:
            if t < t0:
                return (t0, t1)
        return None

    def _spawn_ring_halo_dust(self, count_rings):
        """
        Authentic signature look from orig_20_24s.jpg:
        Every shattered ring dissolves into a 360° glittering circle of fine white pixel dust
        hugging the outside of the glowing white rim!
        """
        if not self.c["fx"]["particles"]:
            return
        avail = self.max_particles - len(self.part_p)
        if avail <= 0:
            return
        n_new = min(max(10, count_rings * 14), 48, avail)
        ang = self.rng.uniform(-math.pi, math.pi, n_new)
        rad = self.core_r + self.rng.uniform(1.0 * self.s, 14.0 * self.s, n_new)
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        # Gentle outward drift so dust forms a dense sparkling circular halo around R_core
        spd = self.rng.uniform(35.0, 145.0, n_new) * self.s
        vx = np.cos(ang + self.rng.normal(0.0, 0.25, n_new)) * spd
        vy = np.sin(ang + self.rng.normal(0.0, 0.25, n_new)) * spd
        life = self.rng.uniform(0.32, 0.78, n_new).astype(np.float32)

        # Mostly crisp white/ice-blue stardust with tiny sparkles of ball color
        bcol = self.ball_palette[self.ball_col_idx % len(self.ball_palette)]
        w_mix = self.rng.uniform(0.75, 1.0, (n_new, 1)).astype(np.float32)
        cols = self.ring_flash_bgr[None, :] * w_mix + bcol[None, :] * (1.0 - w_mix)
        sizes = self.rng.uniform(0.9, 2.0, n_new).astype(np.float32) * self.s

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])
        self.part_size = np.concatenate([self.part_size, sizes])

    def _spawn_finale_shockwave(self):
        """Exploding 360° stardust supernova ring when remaining hits 0 (orig_56_61s.jpg)."""
        n_new = 950
        ang = self.rng.uniform(-math.pi, math.pi, n_new)
        rad = self.core_r + self.rng.uniform(-8.0 * self.s, 22.0 * self.s, n_new)
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        spd = self.rng.uniform(45.0, 340.0, n_new) * self.s
        vx = np.cos(ang) * spd
        vy = np.sin(ang) * spd
        life = self.rng.uniform(1.1, 2.4, n_new).astype(np.float32)
        cols = np.tile(self.ring_flash_bgr[None, :], (n_new, 1)) * self.rng.uniform(0.75, 1.0, (n_new, 1)).astype(np.float32)
        sizes = self.rng.uniform(1.0, 2.4, n_new).astype(np.float32) * self.s

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])
        self.part_size = np.concatenate([self.part_size, sizes])

    def step(self, dt):
        self.t += dt
        remaining = self.n_rings - self.broken

        # Smooth sweeping canyon rotation (slightly faster while escaped for exhilarating spiral feel!)
        omega = self.omega_base * (1.35 if self.is_escaped else 0.72)
        self.rot += omega * dt

        win = self._in_escape_window(self.t)
        nxt = self._next_escape_window(self.t)

        if remaining > 0:
            if win is not None:
                # === ESCAPED OUTSIDE IN THE BLACK CANYON ===
                t0, t1 = win
                if not self.is_escaped:
                    # Just broke out through the gap!
                    self.is_escaped = True
                    self.ball_col_idx += 1
                    dx = self.ball_pos[0] - self.cx
                    dy = self.ball_pos[1] - self.cy
                    self.canyon_ang = math.atan2(dy, dx)
                    # Smoothly snap inner canyon opening right onto the ball's exit angle (already pre-aligned!)
                    cur_gap = self.rot + self.gap_offset[min(self.broken, self.n_rings - 1)]
                    err = (self.canyon_ang - cur_gap + math.pi) % (2.0 * math.pi) - math.pi
                    self.rot += np.clip(err, -0.35, 0.35)
                    self.canyon_r = self.core_r + 18.0 * self.s
                    self.canyon_ang_vel = self.rng.choice([-1.0, 1.0]) * 1.4

                # Shred rings steadily at ~60 rings/sec (1 ring per frame!)
                self.broken_f += self.shatter_rate * dt
                if self.t >= self.end_clear_t - dt * 1.5:
                    self.broken_f = float(self.n_rings)
                new_broken = min(self.n_rings, int(round(self.broken_f)))
                delta = new_broken - self.broken
                if delta > 0:
                    self.broken = new_broken
                    self.shatter_events.append((self.t, delta))
                    self._spawn_ring_halo_dust(delta)

                # Ball visibly rides & bounces OUTSIDE R_core inside the dark curved canyon!
                gap_idx = min(self.broken, self.n_rings - 1)
                canyon_center = self.rot + self.gap_offset[gap_idx]
                canyon_half = self.gap_half[gap_idx] * 0.62
                win_prog = np.clip((self.t - t0) / max(0.05, t1 - t0), 0.0, 1.0)
                is_final_win = (win == self.escape_windows[-1])

                # Near end of a non-final streak, ball arcs back inward toward R_core to get trapped again!
                if not is_final_win and win_prog > 0.84:
                    ret_p = (win_prog - 0.84) / 0.16
                    target_r = self.core_r + (1.0 - ret_p) * 95.0 * self.s - ret_p * 20.0 * self.s
                else:
                    # Dynamic surfing depth out in the dark canyon (visible well outside the glowing white ring!)
                    osc = 0.5 + 0.5 * math.sin(self.t * 4.3 + 0.7)
                    target_r = self.core_r + (38.0 + 92.0 * osc) * self.s

                self.canyon_r += (target_r - self.canyon_r) * min(1.0, dt * 8.0)

                # Ball bounces left & right between the dark canyon's jagged walls (changing color on wall bounce!)
                ang_err = (self.canyon_ang - canyon_center + math.pi) % (2.0 * math.pi) - math.pi
                self.canyon_ang += (omega + self.canyon_ang_vel) * dt
                ang_err_new = (self.canyon_ang - canyon_center + math.pi) % (2.0 * math.pi) - math.pi
                if abs(ang_err_new) > canyon_half:
                    self.canyon_ang_vel = -math.copysign(abs(self.canyon_ang_vel), ang_err_new)
                    self.canyon_ang = canyon_center + math.copysign(canyon_half * 0.96, ang_err_new)
                    self.ball_col_idx += 1

                self.ball_pos[0] = self.cx + math.cos(self.canyon_ang) * self.canyon_r
                self.ball_pos[1] = self.cy + math.sin(self.canyon_ang) * self.canyon_r
                # Keep realistic exit velocity ready for re-entry
                inward_ang = self.canyon_ang + math.pi + self.rng.uniform(-0.4, 0.4)
                self.ball_vel[0] = math.cos(inward_ang) * self.target_speed
                self.ball_vel[1] = math.sin(inward_ang) * self.target_speed

                # Swell eclipse corona & glowing rim during the escape streak (brighter as rings thin out!)
                thin_boost = 0.35 * (self.broken / max(1, self.n_rings))
                target_corona = min(1.30, 0.72 + thin_boost + (0.28 if is_final_win else 0.0))
                self.corona_lvl += (target_corona - self.corona_lvl) * min(1.0, dt * 7.5)
                self.rim_lvl += (1.0 - self.rim_lvl) * min(1.0, dt * 12.0)

            else:
                # === TRAPPED INSIDE THE BLACK CIRCLE (TENSION + MUFFLED AUDIO!) ===
                if self.is_escaped:
                    self.is_escaped = False
                    # Pull cleanly back inside R_core so ball visibly bounces inside the trapped void
                    dx = self.ball_pos[0] - self.cx
                    dy = self.ball_pos[1] - self.cy
                    d = max(1e-5, math.hypot(dx, dy))
                    r_in = self.core_r - self.ball_r - 12.0 * self.s
                    self.ball_pos[0] = self.cx + (dx / d) * r_in
                    self.ball_pos[1] = self.cy + (dy / d) * r_in
                    in_ang = math.atan2(-dy, -dx) + self.rng.uniform(-0.55, 0.55)
                    self.ball_vel[0] = math.cos(in_ang) * self.target_speed
                    self.ball_vel[1] = math.sin(in_ang) * self.target_speed

                # Pure Newtonian bouncing inside the small circular void
                self.ball_vel[1] += self.gravity * dt
                self.ball_pos += self.ball_vel * dt

                dx = self.ball_pos[0] - self.cx
                dy = self.ball_pos[1] - self.cy
                dist = math.hypot(dx, dy)
                max_r = self.core_r - self.ball_r - 2.0 * self.s
                if dist >= max_r and dist > 1e-6:
                    nx, ny = dx / dist, dy / dist
                    vn = self.ball_vel[0] * nx + self.ball_vel[1] * ny
                    if vn > 0:
                        self.ball_vel[0] -= 2.0 * vn * nx
                        self.ball_vel[1] -= 2.0 * vn * ny
                        tx, ty = -ny, nx
                        self.ball_vel[0] += tx * self.rng.uniform(-65.0, 65.0) * self.s
                        self.ball_vel[1] += ty * self.rng.uniform(-65.0, 65.0) * self.s
                        self.ball_col_idx += 1  # Crisp color change on every bounce!
                    self.ball_pos[0] = self.cx + nx * (max_r - 0.5)
                    self.ball_pos[1] = self.cy + ny * (max_r - 0.5)

                # Maintain crisp lively bounce speed
                spd = math.hypot(self.ball_vel[0], self.ball_vel[1])
                if spd > 1e-3:
                    new_spd = spd * 0.90 + self.target_speed * 0.10
                    self.ball_vel *= new_spd / spd

                # Pre-align canyon opening smoothly in the last 0.65s before the next escape so breakout looks 100% seamless!
                if nxt is not None and 0.0 < (nxt[0] - self.t) < 0.65:
                    ball_ang = math.atan2(self.ball_pos[1] - self.cy, self.ball_pos[0] - self.cx)
                    cur_gap = self.rot + self.gap_offset[min(self.broken, self.n_rings - 1)]
                    err = (ball_ang - cur_gap + math.pi) % (2.0 * math.pi) - math.pi
                    self.rot += err * min(1.0, dt * 10.0)

                # Fade corona & rim COMPLETELY back to dim calm midnight slate-blue!
                self.corona_lvl *= math.exp(-dt / 0.24)
                self.rim_lvl *= math.exp(-dt / 0.18)

            # Check if we just hit 0!
            if self.broken >= self.n_rings and self.finale_t is None:
                self.finale_t = self.t
                self.is_escaped = True
                self._spawn_finale_shockwave()
        else:
            # === FINALE AT 0 (SHOCKWAVE + COMPASS RINGS + FADE OUT) ===
            self.corona_lvl *= math.exp(-dt / 0.30)
            self.rim_lvl *= math.exp(-dt / 0.55)
            # Ball gently drifts out of sight
            self.ball_pos += self.ball_vel * dt * 0.35

        # Update trail
        self.ball_trail.append((float(self.ball_pos[0]), float(self.ball_pos[1])))
        if len(self.ball_trail) > self.trail_len:
            self.ball_trail.pop(0)

        # Update particles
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

        # 1. Build crisp ZERO-MOIRÉ Polar Ring Buffer
        polar = self.polar_buf
        polar.fill(0.0)

        if remaining > 0:
            r0_int = max(0, int(self.core_r))
            r_vals = np.arange(r0_int, self.r_max, dtype=np.float32)

            # Exact continuous conveyor shift (integer pitch = zero aliasing bands!)
            rel_idx = (r_vals - self.core_r) / self.pitch
            ring_f = self.broken_f + rel_idx
            ring_i = np.floor(ring_f + 0.5).astype(np.int32)
            dist_to_center = np.abs(ring_f - ring_i) * self.pitch

            # Smooth velvety cosine-like anti-aliased thin lines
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
                g_half = self.gap_half[rv_idx].astype(np.float32)

                # When TRAPPED inside, seal the innermost ~18 rings subtly or keep canyon slightly outside R_core
                # so it feels physically closed until breakout!
                if not self.is_escaped:
                    inner_seal = np.clip((rv_idx - self.broken) / 14.0, 0.0, 1.0)
                    g_half = g_half * (0.12 + 0.88 * inner_seal)

                d_ang = (self.ang_grid[None, :] - g_center[:, None] + math.pi) % (2.0 * math.pi) - math.pi
                ang_edge = np.clip((np.abs(d_ang) - g_half[:, None]) / 0.012, 0.0, 1.0)

                r_norm = np.clip((rv_r - self.core_r) / max(1.0, self.r_max - self.core_r), 0.0, 1.0)
                if self.theme["rainbow"] or self.design == "rainbow_rings":
                    row_col = hsv_to_bgr_array(self.ring_hue[rv_idx] + self.t * 24.0, 0.80, 0.90)
                else:
                    # Silky velvety gradient from mid slate-blue inward to deep midnight outward (NO sine shimmer!)
                    row_col = (
                        self.ring_base_bgr[None, :] * (1.0 - r_norm[:, None] * 0.52)
                        + self.ring_outer_bgr[None, :] * (r_norm[:, None] * 0.52)
                    )

                # Solar Eclipse Corona Blast ONLY during escape streaks (dim & calm when trapped!)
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

            # Seamless wrap padding
            polar[:, 0, :] = polar[:, a_bins, :]
            polar[:, a_bins + 1, :] = polar[:, 1, :]

        # 2. Fast Polar -> Cartesian Remap
        polar_u8 = np.clip(polar, 0, 255).astype(np.uint8)
        frame = cv2.remap(
            polar_u8, self.map_x, self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        frame = cv2.add(frame, self.bg_layer)

        # 3. Clean pure dark central void + blazing white eclipse rim ONLY while breaking out
        core_col = tuple(int(v) for v in self.core_bgr)
        cv2.circle(frame, (int(self.cx), int(self.cy)), int(self.core_r - 1.0 * self.s), core_col, -1, cv2.LINE_AA)

        if remaining > 0 and self.rim_lvl > 0.03:
            rim_col = tuple(int(v) for v in np.clip(self.ring_flash_bgr * min(1.0, self.rim_lvl), 0, 255))
            cv2.circle(
                frame,
                (int(self.cx), int(self.cy)),
                int(self.core_r),
                rim_col,
                max(2, int(round((2.5 + 3.2 * self.rim_lvl) * self.s))),
                cv2.LINE_AA,
            )

        # 4. Soft radial additive bloom during escape streaks (turns inner eclipse into luminous corona!)
        if self.corona_lvl > 0.06:
            small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            bright = np.clip(small.astype(np.float32) - 105.0, 0.0, 255.0)
            blur = cv2.GaussianBlur(bright, (0, 0), sigmaX=7.5 * self.s)
            bloom_full = cv2.resize(blur, (W, H), interpolation=cv2.INTER_LINEAR)
            bloom_gain = float(np.clip(0.25 + 0.55 * min(1.2, self.corona_lvl), 0.22, 0.85))
            frame = np.clip(frame.astype(np.float32) + bloom_full * bloom_gain, 0, 255).astype(np.uint8)

        # 5. Finale Shockwave Flash + Geometric Concentric Tech/Compass Rings at 0 (orig_56_61s.jpg!)
        if self.finale_t is not None:
            dt_fin = self.t - self.finale_t
            # Crisp brief silver flash on frame 0..0.35s
            if dt_fin < 0.35:
                flash_a = (1.0 - dt_fin / 0.35) ** 2.2 * 0.42
                frame = np.clip(frame.astype(np.float32) + 255.0 * flash_a, 0, 255).astype(np.uint8)
            # Expanding crisp concentric geometric rings + ticked compass circle!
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
                # Fine compass tick marks rotating gently around r2
                n_ticks = 96
                for k in range(n_ticks):
                    a = (2.0 * math.pi * k / n_ticks) + dt_fin * 0.35
                    t_len = (10.0 if k % 4 == 0 else 5.0) * self.s
                    x0 = int(self.cx + math.cos(a) * (r2 - t_len))
                    y0 = int(self.cy + math.sin(a) * (r2 - t_len))
                    x1 = int(self.cx + math.cos(a) * (r2 + t_len * 0.5))
                    y1 = int(self.cy + math.sin(a) * (r2 + t_len * 0.5))
                    cv2.line(frame, (x0, y0), (x1, y1), c_main, 1, cv2.LINE_AA)

        # 6. Pure additive glittering 360° stardust particles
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

        # 7. Crisp glowing gem ball + subtle short comet trail (visible inside core AND outside in dark canyon!)
        if self.finale_t is None or (self.t - self.finale_t) < 0.25:
            b_col = self.ball_palette[self.ball_col_idx % len(self.ball_palette)]
            n_tr = len(self.ball_trail)
            for idx, (tx, ty) in enumerate(self.ball_trail):
                frac = (idx + 1) / max(1, n_tr)
                tr = max(1, int(round(self.ball_r * (0.25 + 0.65 * frac))))
                tc = tuple(int(v) for v in np.clip(b_col * (frac ** 1.8) * 0.85, 0, 255))
                cv2.circle(frame, (int(tx), int(ty)), tr, tc, -1, cv2.LINE_AA)

            bx, by = int(round(self.ball_pos[0])), int(round(self.ball_pos[1]))
            for mult, alpha_h in ((3.0, 0.24), (1.8, 0.48)):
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

        # 8. Center bold crisp countdown counter (fades softly during finale like original!)
        if self.c["hud"]["counter"]:
            hud_alpha = 1.0
            if self.finale_t is not None:
                hud_alpha = float(np.clip(1.0 - (self.t - self.finale_t) / 1.4, 0.0, 1.0))
            if hud_alpha > 0.02:
                txt = str(remaining)
                font = cv2.FONT_HERSHEY_SIMPLEX
                f_scale = float(self.c["hud"]["scale"]) * self.s
                thick = max(3, int(round(6.5 * self.s)))
                (tw, th), _ = cv2.getTextSize(txt, font, f_scale, thick)
                tx = int(round(self.cx - tw * 0.5))
                ty = int(round(self.cy + th * 0.5))
                hud_col = tuple(int(v * hud_alpha) for v in hex_to_bgr(self.c["hud"]["color"]))
                cv2.putText(frame, txt, (tx, ty), font, f_scale, hud_col, thick, cv2.LINE_AA)

        return frame


def render_dynamic_audio(stereo_clear, escape_windows, finale_t, duration, cfg, out_wav, sr=48000):
    """
    Authentic binary muffled <-> crystal-clear audio filter driven by the EXACT escape windows:
      - Ball trapped inside core -> deep 360 Hz low-pass muffled underwater sound!
      - Ball escaped outside in canyon -> instant crisp snap (22ms) to 100% clear full-spectrum music!
      - Climax at 0 -> stays crystal clear + delicate shimmering crystal chime!
    """
    A = cfg["audio"]
    n = int(round(duration * sr))
    if len(stereo_clear) < n:
        stereo_clear = np.vstack([stereo_clear, np.zeros((n - len(stereo_clear), 2), dtype=np.float32)])
    else:
        stereo_clear = stereo_clear[:n]

    muffle_hz = float(np.clip(A.get("muffle_hz", 360.0), 150.0, 1600.0))
    sos_lp = butter(4, muffle_hz, btype="lowpass", fs=sr, output="sos")
    stereo_muffled = np.stack([
        sosfiltfilt(sos_lp, stereo_clear[:, 0].astype(np.float64)),
        sosfiltfilt(sos_lp, stereo_clear[:, 1].astype(np.float64)),
    ], axis=1) * float(A.get("muffle_gain", 0.62))

    # Build exact clarity gate from escape windows + finale
    gate = np.zeros(n, dtype=np.float64)
    for t0, t1 in escape_windows:
        i0 = max(0, int(t0 * sr))
        i1 = min(n, int(t1 * sr))
        gate[i0:i1] = 1.0
    if finale_t is not None:
        gate[max(0, int(finale_t * sr)):] = 1.0

    # Smooth 1000 Hz envelope follower (fast 22ms attack, crisp 140ms release back to muffled)
    step = sr // 1000
    g_ds = gate[: (n // step) * step].reshape(-1, step).max(axis=1)
    env_ds = np.zeros_like(g_ds)
    atk_ds = math.exp(-1.0 / max(1.0, float(A.get("attack_ms", 22.0))))
    rel_ds = math.exp(-1.0 / max(1.0, float(A.get("release_ms", 140.0))))
    cur = 0.0
    for idx, val in enumerate(g_ds):
        c = atk_ds if val > cur else rel_ds
        cur = c * cur + (1.0 - c) * val
        env_ds[idx] = cur
    clarity = np.interp(np.arange(n, dtype=np.float64), np.arange(len(env_ds), dtype=np.float64) * step, env_ds)

    mix = stereo_muffled * (1.0 - clarity[:, None]) + stereo_clear.astype(np.float64) * clarity[:, None]

    # Delicate shimmering crystalline chord at the exact moment remaining hits 0!
    sfx_gain = float(A.get("sfx_gain", 0.14))
    if sfx_gain > 0.0 and finale_t is not None:
        i0 = int(finale_t * sr)
        if i0 < n:
            ln = min(int(1.8 * sr), n - i0)
            lt = np.arange(ln, dtype=np.float64) / sr
            chime = np.zeros(ln, dtype=np.float64)
            for freq in (880.0, 1318.51, 1760.0, 2637.02):
                chime += np.sin(2 * math.pi * freq * lt) * np.exp(-lt * 2.8)
            chime *= np.minimum(lt / 0.008, 1.0) * 0.22 * sfx_gain
            mix[i0:i0 + ln, 0] += chime
            mix[i0:i0 + ln, 1] += chime

    fade_n = min(int(0.45 * sr), n)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    mix = np.tanh(mix * 1.06)
    peak = float(np.max(np.abs(mix)))
    if peak > 1e-6:
        mix = mix / peak * 0.92

    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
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
    n_rings = int(cfg["rings"]["count"])
    shatter_rate = float(cfg["rings"].get("shatter_per_sec", 60.0))

    t0 = time.time()
    audio_file = cfg["audio"].get("file")
    if cfg["audio"]["on"]:
        if audio_file:
            print(f"加载外部音乐：{audio_file}", flush=True)
            stereo_clear = load_external_audio(audio_file, dur, float(cfg["audio"].get("start_offset", 0.0)), sr=sr)
        else:
            print(f"合成内置 2am 氛围配乐（{cfg['audio'].get('bpm', 108)} BPM）...", flush=True)
            stereo_clear = generate_lofi_2am_track(dur, bpm=float(cfg["audio"].get("bpm", 108.0)), seed=cfg["seed"], sr=sr)
        escape_windows, exact_rate, end_clear_t = detect_escape_windows(
            stereo_clear, sr=sr, duration=dur, n_rings=n_rings, shatter_rate=shatter_rate
        )
        print(f"规划 {len(escape_windows)} 段「困住闷音 → 破圈清晰」区间（速率 {exact_rate:.1f} 环/秒）：{[(round(a,1), round(b,1)) for a,b in escape_windows]}", flush=True)
    else:
        stereo_clear = None
        escape_windows = [(2.0, max(5.0, dur - 2.2))]
        exact_rate = n_rings / (escape_windows[0][1] - escape_windows[0][0])
        end_clear_t = escape_windows[0][1]

    sim = RingEscapeSim(cfg, escape_windows, exact_rate, end_clear_t, scale=scale)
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
    sub = 3
    dt = 1.0 / (fps * sub)
    best_cover = None
    best_score = -1.0

    for f_idx in range(nf):
        for _ in range(sub):
            sim.step(dt)
        frame = sim.render_frame()
        ff.stdin.write(frame.tobytes())

        rem = sim.n_rings - sim.broken
        if sim.is_escaped and sim.n_rings * 0.25 <= rem <= sim.n_rings * 0.85:
            score = sim.corona_lvl + (0.3 if len(sim.part_p) > 200 else 0.0)
            if score > best_score:
                best_score = score
                best_cover = frame.copy()

        if f_idx == 0 or (f_idx + 1) % (fps * 5) == 0 or f_idx == nf - 1:
            state = "破圈清晰" if sim.is_escaped else "困在圆心"
            print(
                f"  {sim.t:5.1f}s  [{state}]  剩余环数 {rem:4d}/{sim.n_rings}  光晕 {sim.corona_lvl:.2f}  已用 {time.time() - t0:5.1f}s",
                flush=True,
            )

    ff.stdin.close()
    ff.wait()

    if best_cover is not None:
        ok, buf = cv2.imencode(".jpg", best_cover, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            with open(base + "_cover.jpg", "wb") as cf:
                cf.write(buf.tobytes())

    if cfg["audio"]["on"] and stereo_clear is not None:
        render_dynamic_audio(stereo_clear, escape_windows, sim.finale_t, dur, cfg, tmpa, sr=sr)
        L = float(cfg["audio"].get("lufs", -14.0))
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", tmpa, "-af", f"loudnorm=I={L}:TP=-1.5:LRA=20:print_format=json", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
        )
        js = json.loads(r.stderr[r.stderr.rfind("{"): r.stderr.rfind("}") + 1])
        af = (
            f"loudnorm=I={L}:TP=-1.5:LRA=20:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
            f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true"
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmpv, "-i", tmpa,
             "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out],
            check=True,
        )
        os.remove(tmpv)
        os.remove(tmpa)
    else:
        os.replace(tmpv, out)

    print(f"完成：{out}（{dur:.1f} 秒，{sim.W}x{sim.H} @{fps}fps，剩余 {sim.n_rings - sim.broken} 环，用时 {time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
