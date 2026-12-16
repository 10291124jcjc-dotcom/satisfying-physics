#!/usr/bin/env python3
"""
ring_escape.py  破环逃逸解压物理视频（纯代码，支持拖入任意歌曲或内置合成配乐）

玩法（破环逃逸 Ring Escape）：
  纯黑圆心实时倒数剩余环数（如 2000 → 0），外圈密密麻麻套着数千层带缺口的同心旋转细环。
  一颗发光彩球在中心弹跳；每次冲破缺口就会连环撕碎一串圆环、炸出星尘粒子和日食般强光晕。
  核心听觉钩子：小球被困在环里时音乐被低通滤波捂住发闷；每次破圈瞬间音乐踩着鼓点猛地放开变通透清晰。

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
        "ring_base": "#5C688C",
        "ring_outer": "#2C334B",
        "ring_flash": "#F4F8FF",
        "corona": "#B8D0FF",
        "bg": "#030408",
        "core": "#070910",
        "ball_palette": ["#35E2FF", "#FF3D8B", "#7CFF4F", "#B65CFF", "#FF9F2E", "#4D8BFF"],
        "rainbow": False,
    },
    "fire": {
        "ring_base": "#D97828",
        "ring_outer": "#6E2A0B",
        "ring_flash": "#FFF6D1",
        "corona": "#FFB84D",
        "bg": "#060302",
        "core": "#0B0604",
        "ball_palette": ["#FFF07A", "#FF6B2B", "#3BF5FF", "#FF3B6B", "#A6FF4D"],
        "rainbow": False,
    },
    "rainbow": {
        "ring_base": "#FF5C8A",
        "ring_outer": "#3A5BFF",
        "ring_flash": "#FFFFFF",
        "corona": "#E8F4FF",
        "bg": "#040407",
        "core": "#08080D",
        "ball_palette": ["#FFFFFF", "#35F2FF", "#FFE14D", "#FF4AD8", "#5CFF7A"],
        "rainbow": True,
    },
    "neon": {
        "ring_base": "#25C2FF",
        "ring_outer": "#6E1FA8",
        "ring_flash": "#F2FFFF",
        "corona": "#66F0FF",
        "bg": "#03030A",
        "core": "#070714",
        "ball_palette": ["#FF2BD6", "#2EF2FF", "#FFE63B", "#52FF7B"],
        "rainbow": False,
    },
    "aurora": {
        "ring_base": "#24C997",
        "ring_outer": "#283E7A",
        "ring_flash": "#EEFFF8",
        "corona": "#73FFD4",
        "bg": "#020608",
        "core": "#060C10",
        "ball_palette": ["#75FFD2", "#A970FF", "#54C8FF", "#FFE066"],
        "rainbow": False,
    },
    "cosmos": {
        "ring_base": "#8066CC",
        "ring_outer": "#24194A",
        "ring_flash": "#FFF7E6",
        "corona": "#D1B3FF",
        "bg": "#030208",
        "core": "#080614",
        "ball_palette": ["#FFD166", "#5CE1E6", "#FF6B9D", "#9B7CFF"],
        "rainbow": False,
    },
}

DEFAULT = {
    "width": 1080,
    "height": 1920,
    "fps": 60,
    "duration": 35.0,
    "seed": 7,
    "design": "classic_glow",  # classic_glow | wide_bold | rainbow_rings
    "theme": "eclipse",        # eclipse | fire | rainbow | neon | aurora | cosmos
    "rings": {
        "count": 2000,
        "core_radius": 182.0,
        "pitch": 3.25,
        "thickness": 1.65,
        "gap_deg": 56.0,
        "gap_jitter_deg": 18.0,
        "omega": 0.42,
        "reverse_every": 14.0,
    },
    "ball": {
        "radius": 9.0,
        "gravity": 980.0,
        "speed": 640.0,
        "trail": 16,
    },
    "fx": {
        "corona_gain": 0.92,
        "flash_decay": 0.44,
        "particles": True,
        "max_particles": 900,
    },
    "hud": {
        "counter": True,
        "scale": 2.65,
        "color": "#FFFFFF",
    },
    "audio": {
        "on": True,
        "file": None,          # 外部歌曲路径（mp3/wav/m4a），None 时使用内置 2am 氛围合成配乐
        "start_offset": 0.0,   # 外部歌曲截取起始秒数
        "beat_sync": True,     # 破圈爆发自动对齐鼓点/能量峰值
        "muffle_hz": 400.0,    # 困在环内时的低通截止频率（Hz）
        "muffle_gain": 0.66,   # 闷音时的音量系数
        "attack_ms": 18.0,     # 破圈瞬间声音放开速度
        "release_ms": 380.0,   # 重新被困后声音闷回去的速度
        "sfx_gain": 0.24,      # 破环晶莹微响音量
        "bpm": 108.0,          # 内置合成配乐 BPM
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
    """Vectorized HSV (h in [0,360), s,v in [0,1]) -> BGR float32 in [0,255]."""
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
    """Decode any audio file via ffmpeg into float32 stereo numpy array (N, 2)."""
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


def generate_lofi_2am_track(duration, bpm=108.0, seed=7, sr=48000):
    """
    Pure-numpy/scipy lush late-night 2am synthwave / lo-fi track (48kHz stereo).
    Rich high-frequency shimmer, crisp hats, warm chords, and punchy kick/snare
    specifically crafted so the muffled (400 Hz) -> clear (20 kHz) contrast hits hard.
    """
    rng = np.random.default_rng(seed + 101)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0

    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    # Emotional progression: Am9 -> Fmaj7 -> Cmaj7 -> Em7/G
    chords = [
        [220.00, 261.63, 329.63, 392.00, 493.88],  # Am9
        [174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [130.81, 196.00, 246.94, 329.63, 392.00],  # Cmaj7
        [196.00, 246.94, 293.66, 329.63, 440.00],  # G6add9
    ]
    bass_roots = [55.00, 43.65, 65.41, 49.00]  # A1, F1, C2, G1

    n_bars = int(math.ceil(duration / bar_sec)) + 1
    for b in range(n_bars):
        t0 = b * bar_sec
        i0 = int(t0 * sr)
        if i0 >= n:
            break
        i1 = min(n, int((t0 + bar_sec) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        env_pad = np.minimum(lt / 0.14, 1.0) * np.exp(-lt * 0.45)

        # Warm detuned stereo Rhodes + airy octave shimmer pad
        notes = chords[b % len(chords)]
        pad_l = np.zeros_like(lt)
        pad_r = np.zeros_like(lt)
        for idx, freq in enumerate(notes):
            detune = 1.0032 if idx % 2 == 0 else 0.9968
            w1 = np.sin(2 * math.pi * freq * lt) + 0.28 * np.sin(2 * math.pi * freq * 2.0 * lt)
            w2 = np.sin(2 * math.pi * freq * detune * lt) + 0.18 * np.sin(2 * math.pi * freq * 3.0 * lt)
            # High airy shimmer harmonic (disappears when muffled, blooms when clear!)
            shimmer = 0.09 * np.sin(2 * math.pi * freq * 4.0 * lt) * np.exp(-lt * 1.1)
            pad_l += (w1 * 0.72 + w2 * 0.28 + shimmer) * 0.11
            pad_r += (w2 * 0.72 + w1 * 0.28 + shimmer) * 0.11
        L[i0:i1] += pad_l * env_pad
        R[i0:i1] += pad_r * env_pad

        # Deep 808 sub bass pulsing on beats 1 and 2.5
        root = bass_roots[b % len(bass_roots)]
        for sub_off in (0.0, 2.5 * beat_sec):
            si0 = int((t0 + sub_off) * sr)
            if si0 >= n:
                continue
            dur_s = min(beat_sec * 1.9, (n - si0) / sr)
            sn = int(dur_s * sr)
            st = np.arange(sn, dtype=np.float64) / sr
            s_env = np.minimum(st / 0.015, 1.0) * np.exp(-st * 1.4)
            sub = np.sin(2 * math.pi * root * st) + 0.32 * np.sin(2 * math.pi * root * 2.0 * st)
            L[si0:si0 + sn] += sub * s_env * 0.34
            R[si0:si0 + sn] += sub * s_env * 0.34

    # Bell / crystalline arpeggio melody (8th notes) - bright top-end showcase
    n_eighths = int(math.ceil(duration / (beat_sec * 0.5))) + 1
    arp_pattern = [0, 2, 4, 2, 3, 4, 1, 2]
    for e in range(n_eighths):
        te = e * beat_sec * 0.5
        ie0 = int(te * sr)
        if ie0 >= n:
            break
        bar_idx = int(te // bar_sec)
        notes = chords[bar_idx % len(chords)]
        freq = notes[arp_pattern[e % len(arp_pattern)]] * 2.0  # sparkle octave up
        # Gentle lift on drop bars (bars 2, 3, 6, 7...)
        intensity = 1.0 if (bar_idx % 4) in (1, 2, 3) else 0.72
        nd = min(int(0.42 * sr), n - ie0)
        at = np.arange(nd, dtype=np.float64) / sr
        a_env = np.minimum(at / 0.004, 1.0) * np.exp(-at * 7.5)
        bell = (
            np.sin(2 * math.pi * freq * at)
            + 0.35 * np.sin(2 * math.pi * freq * 2.0 * at) * np.exp(-at * 11.0)
            + 0.14 * np.sin(2 * math.pi * freq * 3.0 * at) * np.exp(-at * 16.0)
        )
        pan = 0.5 + 0.35 * math.sin(e * 0.85)
        L[ie0:ie0 + nd] += bell * a_env * 0.13 * intensity * (1.0 - pan * 0.5)
        R[ie0:ie0 + nd] += bell * a_env * 0.13 * intensity * (0.5 + pan * 0.5)

    # Punchy drums (Kick on 1, 2.5, 3; crisp snare on 2, 4; sparkling 16th hats)
    sos_hp_hat = butter(2, 6500.0, btype="highpass", fs=sr, output="sos")
    sos_bp_sn = butter(2, [900.0, 5200.0], btype="bandpass", fs=sr, output="sos")
    hat_noise_base = sosfiltfilt(sos_hp_hat, rng.standard_normal(int(0.08 * sr)))
    sn_noise_base = sosfiltfilt(sos_bp_sn, rng.standard_normal(int(0.22 * sr)))

    n_beats = int(math.ceil(duration / beat_sec)) + 1
    for bt in range(n_beats):
        tb = bt * beat_sec
        step_in_bar = bt % 4

        # Kick on 1 & 3 (plus syncopated 2.5)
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

        # Crisp snare on beats 2 and 4
        if step_in_bar in (1, 3):
            si0 = int(tb * sr)
            if si0 < n:
                sn = min(len(sn_noise_base), n - si0)
                st = np.arange(sn, dtype=np.float64) / sr
                body = np.sin(2 * math.pi * 195.0 * st) * np.exp(-st * 24.0) * 0.22
                snap = sn_noise_base[:sn] * np.exp(-st * 15.0) * 0.34
                L[si0:si0 + sn] += body + snap
                R[si0:si0 + sn] += body + snap * 0.94

        # Sparkling 16th-note hi-hats (huge contrast when muffled vs clear!)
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

    # Gentle stereo sidechain-like glue + soft saturation
    stereo = np.stack([L, R], axis=1)
    stereo = np.tanh(stereo * 1.15)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / peak * 0.90
    return stereo.astype(np.float32)


def detect_beat_drops(stereo, sr=48000, duration=35.0):
    """
    Analyze stereo audio (pure scipy/numpy) to locate major beat/drop timestamps
    for beat-synced ring breakout waves.
    """
    mono = 0.5 * (stereo[:, 0].astype(np.float64) + stereo[:, 1].astype(np.float64))
    # Low-mid kick/bass onset band + full-band energy
    sos_low = butter(2, [45.0, 220.0], btype="bandpass", fs=sr, output="sos")
    low = sosfiltfilt(sos_low, mono)

    hop = int(sr * 0.02)  # 50 Hz envelope
    n_frames = len(mono) // hop
    low_e = np.sqrt(np.mean(low[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    full_e = np.sqrt(np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)

    # Onset novelty = positive flux of low + full energy
    novelty = np.maximum(0.0, np.diff(low_e, prepend=low_e[0])) * 1.6 + np.maximum(0.0, np.diff(full_e, prepend=full_e[0]))
    if np.max(novelty) > 1e-9:
        novelty /= np.max(novelty)

    # Target ~1 major breakout burst every ~2.2-3.2 seconds (so viewer gets repeated muffled->clear thrills!)
    min_dist = int(1.8 / 0.02)
    peaks, props = find_peaks(novelty, distance=min_dist, prominence=0.06)
    times = peaks * 0.02

    # Keep inside [1.2s, duration - 2.6s] and ensure good spacing
    times = [float(x) for x in times if 1.2 <= x <= duration - 2.6]
    if len(times) < max(5, int(duration / 4.5)):
        # Fallback clean rhythmic grid if track is super ambient
        step = max(2.2, (duration - 4.0) / max(6, int(duration / 3.0)))
        times = [float(1.6 + i * step) for i in range(int((duration - 4.0) / step))]
    return sorted(times)


def build_polar_lut(W, H, r_max, a_bins=720):
    """
    Precompute (map_x, map_y) for cv2.remap from padded polar buffer
    shape (r_bins, a_bins + 2, 3) -> Cartesian (H, W, 3).
    Zero seam across theta = +/- pi.
    """
    cx, cy = W * 0.5, H * 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)  # [-pi, pi]
    # Map angle [-pi, pi] -> [1.0, a_bins + 1.0) in padded polar image
    map_x = ((th + math.pi) / (2.0 * math.pi)) * a_bins + 1.0
    map_y = np.clip(rr, 0.0, r_max - 1.001)
    return map_x.astype(np.float32), map_y.astype(np.float32), rr


class RingEscapeSim:
    def __init__(self, cfg, beat_times, scale=1.0):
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

        # Design geometry overrides
        R = cfg["rings"]
        self.n_rings = int(R["count"])
        self.core_r = float(R["core_radius"]) * s
        pitch_mult = 1.45 if self.design == "wide_bold" else (1.15 if self.design == "rainbow_rings" else 1.0)
        thick_mult = 1.65 if self.design == "wide_bold" else (1.25 if self.design == "rainbow_rings" else 1.0)
        self.pitch = float(R["pitch"]) * pitch_mult * s
        self.thick = float(R["thickness"]) * thick_mult * s
        self.base_gap = math.radians(float(R["gap_deg"]))
        self.gap_jitter = math.radians(float(R["gap_jitter_deg"]))
        self.omega_base = float(R["omega"])
        self.reverse_every = float(R["reverse_every"])

        # Precompute per-ring organic jagged canyon angles (iconic eclipse silhouette!)
        self.gap_offset = np.zeros(self.n_rings, dtype=np.float64)
        self.gap_half = np.zeros(self.n_rings, dtype=np.float64)
        self.ring_hue = np.linspace(0.0, 360.0 * 3.0, self.n_rings, dtype=np.float32)

        walk = 0.0
        for i in range(self.n_rings):
            # Smooth slow spiral drift + medium wave + fine feathery jagged edge
            walk += self.rng.normal(0.0, 0.018)
            feather = (
                0.24 * math.sin(i * 0.055)
                + 0.14 * math.cos(i * 0.17 + 1.1)
                + self.rng.normal(0.0, 0.095)
            )
            self.gap_offset[i] = walk + feather
            self.gap_half[i] = np.clip(
                self.base_gap * 0.5 + self.rng.normal(0.0, self.gap_jitter * 0.45),
                math.radians(16.0),
                math.radians(52.0),
            )

        # Schedule beat-synced breakout waves so remaining hits 0 right near climax!
        self.duration = float(cfg["duration"])
        self.beat_sync = bool(cfg["audio"].get("beat_sync", True))
        self.beat_times = list(beat_times)
        self._build_wave_schedule()

        # Global rotation state
        self.rot = 0.25
        self.broken = 0
        self.smooth_broken = 0.0
        self.t = 0.0

        # Ball physics state (inside central void)
        B = cfg["ball"]
        self.ball_r = float(B["radius"]) * s
        self.gravity = float(B["gravity"]) * s
        self.target_speed = float(B["speed"]) * s
        self.ball_pos = np.array([self.cx + 12.0 * s, self.cy - self.core_r * 0.35], dtype=np.float64)
        self.ball_vel = np.array([self.target_speed * 0.58, -self.target_speed * 0.52], dtype=np.float64)
        self.ball_trail = []
        self.trail_len = int(B["trail"])
        self.ball_palette = [hex_to_bgr(c) for c in self.theme["ball_palette"]]
        self.ball_color_idx = 0.0

        # Visual FX state
        self.flash = 0.0             # 0..1+ solar eclipse corona burst
        self.breakout_energy = 0.0   # drives ring inner rim glow
        self.max_particles = int(cfg["fx"]["max_particles"])
        self.part_p = np.zeros((0, 2), dtype=np.float32)
        self.part_v = np.zeros((0, 2), dtype=np.float32)
        self.part_life = np.zeros(0, dtype=np.float32)
        self.part_max_life = np.zeros(0, dtype=np.float32)
        self.part_col = np.zeros((0, 3), dtype=np.float32)

        # Event log for audio muffled<->clear envelope and crystalline SFX
        self.shatter_events = []  # list of (t, count_broken)
        self.clarity_track = []   # per-frame (t, is_breaking_float)

        # Precompute polar LUT + color arrays
        self.a_bins = 540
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

        # Precompute central void soft mask (keeps center crisp pure dark)
        edge = np.clip((self.rr_grid - (self.core_r - 2.5 * s)) / (3.0 * s), 0.0, 1.0)
        self.outside_core_mask = edge[..., None].astype(np.float32)

    def _build_wave_schedule(self):
        """
        Design exhilarating wave bursts synchronized to beat_times:
        Between waves: ball bounces inside (muffled audio -> tension!).
        On each beat wave: canyon aligns -> rapid chain-shatter burst (clear audio + eclipse flash!).
        Final wave: thrilling rapid countdown right to 0 at duration - 1.6s!
        """
        end_clear_t = max(4.0, self.duration - 1.65)
        waves = []
        valid_beats = [t for t in self.beat_times if 1.3 <= t <= end_clear_t - 2.0]
        if not valid_beats:
            valid_beats = list(np.linspace(2.0, end_clear_t - 2.5, max(5, int(self.duration / 4.0))))

        # Add final climax wave that finishes all remaining rings right on end_clear_t
        n_w = len(valid_beats)
        # Allocate ring budget across waves: growing excitement, big climax at the end
        weights = np.linspace(0.65, 1.45, n_w) * self.rng.uniform(0.75, 1.30, n_w)
        final_share = 0.16  # last 16% bursts cleanly into 0
        wave_counts = np.maximum(18, np.round(weights / weights.sum() * (self.n_rings * (1.0 - final_share))).astype(int))
        # Clamp sum so final wave has remaining
        diff = int(self.n_rings * (1.0 - final_share)) - int(wave_counts.sum())
        if len(wave_counts) > 0:
            wave_counts[-1] = max(20, wave_counts[-1] + diff)

        for idx, (tb, cnt) in enumerate(zip(valid_beats, wave_counts)):
            # Wave open window ~0.55s to 1.25s depending on burst size
            dur_w = float(np.clip(0.55 + (cnt / max(1, self.n_rings)) * 4.5, 0.55, 1.35))
            waves.append({"t0": tb, "t1": min(end_clear_t - 0.6, tb + dur_w), "target_add": int(cnt), "done": False})

        # Final sweep wave right into 0
        final_t0 = max(end_clear_t - 2.1, (waves[-1]["t1"] + 0.5) if waves else 2.0)
        waves.append({"t0": final_t0, "t1": end_clear_t, "target_add": self.n_rings, "final": True, "done": False})
        self.waves = waves

        # Precompute cumulative target broken rings after each wave
        cum = 0
        for w in self.waves:
            if w.get("final"):
                w["cum_target"] = self.n_rings
            else:
                cum = min(self.n_rings - 60, cum + w["target_add"])
                w["cum_target"] = cum

    def _active_wave(self, t):
        for w in self.waves:
            if w["t0"] <= t <= w["t1"]:
                return w
        return None

    def _spawn_particles(self, angle, count_broken):
        if not self.c["fx"]["particles"] or len(self.part_p) >= self.max_particles:
            return
        n_new = min(max(4, count_broken * 4), 28, self.max_particles - len(self.part_p))
        if n_new <= 0:
            return
        spread = self.rng.normal(0.0, 0.55, n_new)
        ang = angle + spread
        rad = self.core_r + self.rng.uniform(0.0, 34.0 * self.s, n_new)
        px = self.cx + np.cos(ang) * rad
        py = self.cy + np.sin(ang) * rad
        spd = self.rng.uniform(70.0, 320.0, n_new) * self.s
        vx = np.cos(ang + self.rng.normal(0.0, 0.35, n_new)) * spd
        vy = np.sin(ang + self.rng.normal(0.0, 0.35, n_new)) * spd
        life = self.rng.uniform(0.28, 0.72, n_new).astype(np.float32)

        # Sparkling silver-white + ball accent color particles
        c_ball = self._current_ball_color()
        mix = self.rng.uniform(0.55, 1.0, (n_new, 1)).astype(np.float32)
        cols = self.ring_flash_bgr[None, :] * mix + c_ball[None, :] * (1.0 - mix)

        self.part_p = np.vstack([self.part_p, np.stack([px, py], axis=1).astype(np.float32)])
        self.part_v = np.vstack([self.part_v, np.stack([vx, vy], axis=1).astype(np.float32)])
        self.part_life = np.concatenate([self.part_life, life])
        self.part_max_life = np.concatenate([self.part_max_life, life])
        self.part_col = np.vstack([self.part_col, cols.astype(np.float32)])

    def _current_ball_color(self):
        pal = self.ball_palette
        n = len(pal)
        f = self.ball_color_idx % n
        i0 = int(f)
        i1 = (i0 + 1) % n
        frac = f - i0
        return pal[i0] * (1.0 - frac) + pal[i1] * frac

    def step(self, dt):
        self.t += dt
        # Subtle smooth rotation direction shifts for hypnotic variety
        rot_dir = 1.0 if int(self.t // self.reverse_every) % 2 == 0 else -1.0
        self.rot += self.omega_base * rot_dir * dt

        # Ball color gently shifts over time & jumps slightly on breakouts
        self.ball_color_idx += dt * 0.28

        # Newtonian ball physics inside the active innermost boundary
        self.ball_vel[1] += self.gravity * dt
        self.ball_pos += self.ball_vel * dt

        dx = self.ball_pos[0] - self.cx
        dy = self.ball_pos[1] - self.cy
        dist = math.hypot(dx, dy)
        ball_ang = math.atan2(dy, dx)

        active_wave = self._active_wave(self.t)
        remaining = self.n_rings - self.broken
        bounced_this_step = False
        broken_now = 0

        if remaining > 0:
            # Effective inner boundary radius (when breaking out, ball darts slightly into the canyon!)
            max_r = self.core_r - self.ball_r + (28.0 * self.s if active_wave is not None else 0.0)
            if dist >= max_r and dist > 1e-6:
                nx, ny = dx / dist, dy / dist
                vn = self.ball_vel[0] * nx + self.ball_vel[1] * ny

                # Check if inside innermost ring gap OR wave breakout is active
                inner_gap_ang = self.rot + self.gap_offset[self.broken]
                ang_diff = abs((ball_ang - inner_gap_ang + math.pi) % (2.0 * math.pi) - math.pi)
                in_gap = ang_diff <= self.gap_half[self.broken]

                if active_wave is None and in_gap and self.broken < self.n_rings - 8:
                    # Organic mini-break (1-3 rings) during tension phase for real physical feel!
                    broken_now = min(int(self.rng.integers(1, 4)), remaining - 1)
                # Specular reflection + keep energetic lively speed
                if vn > 0:
                    self.ball_vel[0] -= 2.0 * vn * nx
                    self.ball_vel[1] -= 2.0 * vn * ny
                    # Slight tangential spin kick so ball explores the full circle
                    tx, ty = -ny, nx
                    self.ball_vel[0] += tx * self.rng.uniform(-55.0, 55.0) * self.s
                    self.ball_vel[1] += ty * self.rng.uniform(-55.0, 55.0) * self.s
                    bounced_this_step = True
                self.ball_pos[0] = self.cx + nx * (max_r - 0.5)
                self.ball_pos[1] = self.cy + ny * (max_r - 0.5)

            # Regulate ball speed cleanly so motion is always crisp and kinetic
            spd = math.hypot(self.ball_vel[0], self.ball_vel[1])
            desired_spd = self.target_speed * (1.28 if active_wave is not None else 1.0)
            if spd > 1e-3:
                blend = 0.08 if not bounced_this_step else 0.35
                new_spd = spd * (1.0 - blend) + desired_spd * blend
                self.ball_vel *= new_spd / spd

            # Beat-synced wave chain-shatter!
            if active_wave is not None:
                # Smoothly align the canyon gap right toward the ball during the wave burst
                inner_gap_ang = self.rot + self.gap_offset[self.broken]
                err = (ball_ang - inner_gap_ang + math.pi) % (2.0 * math.pi) - math.pi
                self.rot += err * min(1.0, dt * 8.5)

                # Progress smoothly through the wave's target ring count with exciting bursts
                prog = np.clip((self.t - active_wave["t0"]) / max(1e-4, active_wave["t1"] - active_wave["t0"]), 0.0, 1.0)
                eased = prog ** 0.72 if not active_wave.get("final") else prog ** 1.15
                start_b = active_wave.setdefault("start_broken", self.broken)
                want_broken = int(round(start_b + (active_wave["cum_target"] - start_b) * eased))
                if want_broken > self.broken:
                    broken_now += (want_broken - self.broken)
            elif self.waves and self.t > self.waves[-1]["t1"] and remaining > 0:
                # Guarantee clean finish right to 0 at climax!
                broken_now += remaining
        else:
            # All 0 rings escaped! Ball orbits & flies freely in open black space
            if self.ball_pos[0] < 40 * self.s or self.ball_pos[0] > self.W - 40 * self.s:
                self.ball_vel[0] *= -0.95
            if self.ball_pos[1] < 40 * self.s or self.ball_pos[1] > self.H - 40 * self.s:
                self.ball_vel[1] *= -0.95

        if broken_now > 0:
            broken_now = min(broken_now, self.n_rings - self.broken)
            self.broken += broken_now
            self.shatter_events.append((self.t, broken_now))
            # Eclipse corona flare + ball color spark + stardust burst!
            boost = min(0.42, 0.06 + broken_now * 0.025)
            self.flash = min(1.08, self.flash + boost)
            self.breakout_energy = min(1.0, self.breakout_energy + 0.28)
            self.ball_color_idx += 0.04 * min(broken_now, 6)
            self._spawn_particles(ball_ang, broken_now)

        # Smooth inward conveyor glide of remaining rings
        self.smooth_broken += (self.broken - self.smooth_broken) * min(1.0, dt * 16.0)

        # Decay corona flash & breakout glow
        decay = float(self.c["fx"]["flash_decay"])
        self.flash *= math.exp(-dt / max(0.08, decay))
        self.breakout_energy *= math.exp(-dt / 0.32)

        # Update trail
        self.ball_trail.append((float(self.ball_pos[0]), float(self.ball_pos[1])))
        if len(self.ball_trail) > self.trail_len:
            self.ball_trail.pop(0)

        # Update particles
        if len(self.part_p) > 0:
            self.part_p += self.part_v * dt
            self.part_v *= math.exp(-dt * 2.2)
            self.part_life -= dt
            alive = self.part_life > 0
            self.part_p = self.part_p[alive]
            self.part_v = self.part_v[alive]
            self.part_life = self.part_life[alive]
            self.part_max_life = self.part_max_life[alive]
            self.part_col = self.part_col[alive]

    def render_frame(self):
        H, W = self.H, self.W
        remaining = self.n_rings - self.broken
        a_bins = self.a_bins

        # 1. Build compact Polar Ring Buffer (r_max, a_bins + 2, 3)
        polar = self.polar_buf
        polar.fill(0.0)

        if remaining > 0:
            # Radial pixel coordinates from core_r to r_max
            r0_int = max(0, int(self.core_r - 2 * self.s))
            r_vals = np.arange(r0_int, self.r_max, dtype=np.float32)

            # Continuous ring index corresponding to each radial pixel
            rel_idx = (r_vals - self.core_r) / self.pitch
            ring_f = self.smooth_broken + rel_idx
            ring_i = np.floor(ring_f + 0.5).astype(np.int32)
            dist_to_center = np.abs(ring_f - ring_i) * self.pitch

            # Crisp anti-aliased thin concentric rings
            half_t = self.thick * 0.5
            aa = max(0.85, 0.95 * self.s)
            ring_alpha = np.clip(1.0 - (dist_to_center - half_t) / aa, 0.0, 1.0)

            valid = (ring_i >= self.broken) & (ring_i < self.n_rings) & (r_vals >= self.core_r - 1.0)
            ring_alpha *= valid.astype(np.float32)

            valid_rows = np.nonzero(ring_alpha > 0.01)[0]
            if len(valid_rows) > 0:
                rv_idx = ring_i[valid_rows]
                rv_alpha = ring_alpha[valid_rows]
                rv_r = r_vals[valid_rows]

                # Angular gap mask per row (vectorized!)
                # diff = abs(wrap(ang_grid - (rot + gap_offset[i]))) > gap_half[i]
                g_center = (self.rot + self.gap_offset[rv_idx]).astype(np.float32)
                g_half = self.gap_half[rv_idx].astype(np.float32)
                d_ang = (self.ang_grid[None, :] - g_center[:, None] + math.pi) % (2.0 * math.pi) - math.pi
                # Crisp anti-aliased gap edge
                ang_edge = np.clip((np.abs(d_ang) - g_half[:, None]) / 0.014, 0.0, 1.0)

                # Radial gradient + Solar Eclipse Corona Flash (the iconic blinding inner halo!)
                r_norm = np.clip((rv_r - self.core_r) / max(1.0, self.r_max - self.core_r), 0.0, 1.0)
                if self.theme["rainbow"] or self.design == "rainbow_rings":
                    row_col = hsv_to_bgr_array(self.ring_hue[rv_idx] + self.t * 28.0, 0.82, 0.92)
                else:
                    row_col = (
                        self.ring_base_bgr[None, :] * (1.0 - r_norm[:, None] * 0.58)
                        + self.ring_outer_bgr[None, :] * (r_norm[:, None] * 0.58)
                    )

                # Inner corona luminescence (crisp luminous rings even at peak eclipse flash!)
                flash_lvl = min(1.05, self.flash) * float(self.c["fx"]["corona_gain"])
                spread = (75.0 + 245.0 * min(1.0, flash_lvl)) * self.s
                corona_falloff = np.exp(-(rv_r - self.core_r) / max(1.0, spread))
                # Permanent subtle eclipse rim + explosive white-blue breakout flash
                rim_glow = np.exp(-(rv_r - self.core_r) / (22.0 * self.s)) * (0.26 + 0.64 * self.breakout_energy)
                glow_amt = np.clip(corona_falloff * flash_lvl * 0.96 + rim_glow, 0.0, 1.05)

                # Blend ring base color toward incandescent flash white while preserving fine ring grooves
                blend_w = np.clip(glow_amt * 0.82, 0.0, 0.92)[:, None]
                lit_col = row_col * (1.0 - blend_w) + self.ring_flash_bgr[None, :] * blend_w
                lit_col = lit_col + self.corona_bgr[None, :] * (glow_amt[:, None] * 0.28)

                # Slight brightness modulation across rings for hypnotic moiré depth
                shimmer = (0.90 + 0.10 * np.sin(rv_idx * 0.35 + self.t * 2.5))[:, None]
                lit_col = np.clip(lit_col * shimmer, 0.0, 255.0)

                # Fill padded polar buffer (columns 1..a_bins)
                mask = (rv_alpha[:, None] * ang_edge)[..., None]
                polar[r0_int + valid_rows, 1 : a_bins + 1, :] = lit_col[:, None, :] * mask

            # Ambient eclipse glow halo right outside core_r (controlled so ring lines stay sharp)
            halo_r = np.arange(max(0, int(self.core_r - 10 * self.s)), min(self.r_max, int(self.core_r + 160 * self.s)))
            if len(halo_r) > 0:
                h_dist = np.abs(halo_r.astype(np.float32) - self.core_r)
                h_spread = (12.0 + 52.0 * min(1.0, self.flash)) * self.s
                h_int = np.exp(-h_dist / max(1.0, h_spread)) * (0.12 + 0.36 * min(1.0, self.flash))
                polar[halo_r, 1 : a_bins + 1, :] += self.corona_bgr[None, None, :] * h_int[:, None, None]

            # Seamless wrap padding at angle boundary
            polar[:, 0, :] = polar[:, a_bins, :]
            polar[:, a_bins + 1, :] = polar[:, 1, :]

        # 2. Fast C++ AVX2 Polar -> Cartesian Remap onto 1080x1920!
        polar_u8 = np.clip(polar, 0, 255).astype(np.uint8)
        frame = cv2.remap(
            polar_u8, self.map_x, self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # Add base dark background & clean inner black void
        frame = cv2.add(frame, self.bg_layer)

        # Crisp dark circular void at center (subtle glowing rim on breakout!)
        core_col = tuple(int(v) for v in self.core_bgr)
        cv2.circle(frame, (int(self.cx), int(self.cy)), int(self.core_r - 1.5 * self.s), core_col, -1, cv2.LINE_AA)

        # Subtle inner eclipse ring rim around void
        if remaining > 0:
            rim_intensity = float(np.clip(0.28 + 0.72 * min(1.0, self.flash + self.breakout_energy * 0.5), 0.0, 1.0))
            rim_col = tuple(int(v) for v in np.clip(self.ring_flash_bgr * rim_intensity, 0, 255))
            cv2.circle(
                frame,
                (int(self.cx), int(self.cy)),
                int(self.core_r),
                rim_col,
                max(1, int(round((1.6 + 1.8 * min(1.0, self.flash)) * self.s))),
                cv2.LINE_AA,
            )

        # 3. Soft radial additive bloom pass (quarter-res Gaussian = silky cinema glow in <1ms!)
        if self.flash > 0.06 or self.breakout_energy > 0.08:
            small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            bright = np.clip(small.astype(np.float32) - 125.0, 0.0, 255.0)
            blur = cv2.GaussianBlur(bright, (0, 0), sigmaX=6.0 * self.s)
            bloom_full = cv2.resize(blur, (W, H), interpolation=cv2.INTER_LINEAR)
            bloom_gain = float(np.clip(0.20 + 0.36 * min(1.0, self.flash), 0.18, 0.56))
            frame = np.clip(frame.astype(np.float32) + bloom_full * bloom_gain, 0, 255).astype(np.uint8)

        # 4. Draw sparkling stardust shatter particles (pure additive luminance - never dark specks!)
        if len(self.part_p) > 0:
            ratios = np.clip(self.part_life / np.maximum(1e-4, self.part_max_life), 0.0, 1.0)
            pts = self.part_p.astype(np.int32)
            cols = np.clip(self.part_col * ratios[:, None], 0, 255).astype(np.uint8)
            p_layer = np.zeros_like(frame)
            for (px, py), col, rr_ratio in zip(pts, cols, ratios):
                if 0 <= px < W and 0 <= py < H:
                    pr = max(1, int(round((1.3 + 1.6 * rr_ratio) * self.s)))
                    cv2.circle(p_layer, (int(px), int(py)), pr, (int(col[0]), int(col[1]), int(col[2])), -1, cv2.LINE_AA)
            frame = cv2.add(frame, p_layer)

        # 5. Draw glowing neon ball + comet motion trail
        b_col = self._current_ball_color()
        n_tr = len(self.ball_trail)
        for idx, (tx, ty) in enumerate(self.ball_trail):
            frac = (idx + 1) / max(1, n_tr)
            tr = max(1, int(round(self.ball_r * (0.28 + 0.68 * frac))))
            tc = tuple(int(v) for v in np.clip(b_col * (frac ** 1.7) * 0.85, 0, 255))
            cv2.circle(frame, (int(tx), int(ty)), tr, tc, -1, cv2.LINE_AA)

        bx, by = int(round(self.ball_pos[0])), int(round(self.ball_pos[1]))
        # Additive outer halo around ball
        for mult, alpha_h in ((3.2, 0.20), (2.0, 0.42)):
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

        # Vivid neon shell + hot white core
        cv2.circle(frame, (bx, by), max(2, int(round(self.ball_r))), tuple(int(v) for v in b_col), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), max(1, int(round(self.ball_r * 0.56))), (255, 255, 255), -1, cv2.LINE_AA)

        # 6. Center countdown counter (crisp bold white sans-serif)
        if self.c["hud"]["counter"]:
            txt = str(remaining)
            font = cv2.FONT_HERSHEY_DUPLEX
            f_scale = float(self.c["hud"]["scale"]) * self.s
            thick = max(2, int(round(5.0 * self.s)))
            (tw, th), _ = cv2.getTextSize(txt, font, f_scale, thick)
            tx = int(round(self.cx - tw * 0.5))
            ty = int(round(self.cy + th * 0.5))
            hud_col = tuple(int(v) for v in hex_to_bgr(self.c["hud"]["color"]))
            # Subtle glow behind counter when flashing
            if self.flash > 0.25:
                cv2.putText(frame, txt, (tx, ty), font, f_scale, (215, 225, 255), thick + max(2, int(3 * self.s)), cv2.LINE_AA)
            cv2.putText(frame, txt, (tx, ty), font, f_scale, hud_col, thick, cv2.LINE_AA)

        return frame


def render_dynamic_audio(stereo_clear, shatter_events, duration, cfg, out_wav, sr=48000):
    """
    Core Ring Escape audio psychology engine:
    - Trapped inside rings -> strongly muffled low-pass filter (e.g. 400 Hz)
    - Ring breakout / chain-shatter -> instantaneous snap to crystal-clear full frequency!
    - Subtle pentatonic crystalline shimmer SFX layered on ring shatters.
    """
    A = cfg["audio"]
    n = int(round(duration * sr))
    if len(stereo_clear) < n:
        pad = np.zeros((n - len(stereo_clear), 2), dtype=np.float32)
        stereo_clear = np.vstack([stereo_clear, pad])
    else:
        stereo_clear = stereo_clear[:n]

    # 1. Pre-compute deeply muffled version (4th-order Butterworth low-pass)
    muffle_hz = float(np.clip(A.get("muffle_hz", 400.0), 150.0, 2000.0))
    sos_lp = butter(4, muffle_hz, btype="lowpass", fs=sr, output="sos")
    stereo_muffled = np.stack([
        sosfiltfilt(sos_lp, stereo_clear[:, 0].astype(np.float64)),
        sosfiltfilt(sos_lp, stereo_clear[:, 1].astype(np.float64)),
    ], axis=1) * float(A.get("muffle_gain", 0.66))

    # 2. Build per-sample clarity envelope [0 = muffled, 1 = crystal clear]
    gate = np.zeros(n, dtype=np.float64)
    hold_samples = int(0.28 * sr)
    for ev_t, cnt in shatter_events:
        i0 = int(ev_t * sr)
        if i0 >= n:
            continue
        # Bigger bursts hold full clarity longer; single mini-breaks flash clarity briefly
        dur_s = hold_samples if cnt >= 3 else int(0.14 * sr)
        i1 = min(n, i0 + dur_s)
        gate[i0:i1] = 1.0

    # Once all rings reach 0 near the end, stay gloriously crystal clear!
    if shatter_events:
        last_t = shatter_events[-1][0]
        if last_t > duration - 3.5:
            gate[int(last_t * sr):] = 1.0

    # Fast crisp attack (18ms) + smooth hypnotic release (380ms) back into muffled tension
    atk = math.exp(-1.0 / max(1.0, (float(A.get("attack_ms", 18.0)) / 1000.0) * sr))
    rel = math.exp(-1.0 / max(1.0, (float(A.get("release_ms", 380.0)) / 1000.0) * sr))

    # Downsample gate to 1000 Hz for fast exact envelope follower, then linearly upsample
    step = sr // 1000
    g_ds = gate[: (n // step) * step].reshape(-1, step).max(axis=1)
    env_ds = np.zeros_like(g_ds)
    atk_ds = math.exp(-1.0 / max(1.0, float(A.get("attack_ms", 18.0))))
    rel_ds = math.exp(-1.0 / max(1.0, float(A.get("release_ms", 380.0))))
    cur = 0.0
    for idx, val in enumerate(g_ds):
        c = atk_ds if val > cur else rel_ds
        cur = c * cur + (1.0 - c) * val
        env_ds[idx] = cur
    clarity = np.interp(np.arange(n, dtype=np.float64), np.arange(len(env_ds), dtype=np.float64) * step, env_ds)

    mix = stereo_muffled * (1.0 - clarity[:, None]) + stereo_clear.astype(np.float64) * clarity[:, None]

    # 3. Subtle crystalline shatter shimmer SFX (rate-limited musical pentatonic ticks)
    sfx_gain = float(A.get("sfx_gain", 0.24))
    if sfx_gain > 0.0 and shatter_events:
        rng = np.random.default_rng(cfg["seed"] + 55)
        pentatonic = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51]
        sfx_l = np.zeros(n, dtype=np.float64)
        sfx_r = np.zeros(n, dtype=np.float64)
        last_tick_t = -1.0
        note_idx = 0
        for ev_t, cnt in shatter_events:
            if ev_t - last_tick_t < 0.045:
                continue
            last_tick_t = ev_t
            i0 = int(ev_t * sr)
            if i0 >= n:
                continue
            freq = pentatonic[note_idx % len(pentatonic)] * (1.0 if cnt < 10 else 1.5)
            note_idx += 1
            ln = min(int(0.085 * sr), n - i0)
            lt = np.arange(ln, dtype=np.float64) / sr
            ping = (
                np.sin(2 * math.pi * freq * lt)
                + 0.35 * np.sin(2 * math.pi * freq * 2.0 * lt)
            ) * np.minimum(lt / 0.002, 1.0) * np.exp(-lt * 42.0)
            amp = min(0.18, 0.055 + cnt * 0.008) * sfx_gain
            pan = rng.uniform(0.35, 0.65)
            sfx_l[i0:i0 + ln] += ping * amp * (1.0 - pan) * 1.4
            sfx_r[i0:i0 + ln] += ping * amp * pan * 1.4
        mix[:, 0] += sfx_l
        mix[:, 1] += sfx_r

    # Smooth fade-out on last 0.4s
    fade_n = min(int(0.40 * sr), n)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    mix = np.tanh(mix * 1.08)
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
    ap.add_argument("--rings", type=int, default=None, help="覆盖初始环数（如 1000 / 2000）")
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
    # 1. Prepare audio first so beat drops drive the physics breakout choreography!
    audio_file = cfg["audio"].get("file")
    if cfg["audio"]["on"]:
        if audio_file:
            print(f"加载外部音乐：{audio_file}", flush=True)
            stereo_clear = load_external_audio(audio_file, dur, float(cfg["audio"].get("start_offset", 0.0)), sr=sr)
        else:
            print(f"合成内置 2am 氛围配乐（{cfg['audio'].get('bpm', 108)} BPM）...", flush=True)
            stereo_clear = generate_lofi_2am_track(dur, bpm=float(cfg["audio"].get("bpm", 108.0)), seed=cfg["seed"], sr=sr)
        beat_times = detect_beat_drops(stereo_clear, sr=sr, duration=dur) if cfg["audio"].get("beat_sync", True) else []
        print(f"检测到 {len(beat_times)} 个踩点破圈节点：{[round(x, 1) for x in beat_times[:8]]}", flush=True)
    else:
        stereo_clear = None
        beat_times = []

    # 2. Run simulation & stream raw BGR frames directly into FFmpeg
    sim = RingEscapeSim(cfg, beat_times, scale=scale)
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

        # Pick dramatic eclipse-flash frame around mid-countdown for cover!
        rem = sim.n_rings - sim.broken
        if sim.n_rings * 0.20 <= rem <= sim.n_rings * 0.85:
            score = sim.flash + (0.2 if sim.breakout_energy > 0.3 else 0.0)
            if score > best_score:
                best_score = score
                best_cover = frame.copy()

        if f_idx == 0 or (f_idx + 1) % (fps * 5) == 0 or f_idx == nf - 1:
            print(
                f"  {sim.t:5.1f}s  剩余环数 {rem:4d}/{sim.n_rings}  光晕 {sim.flash:.2f}  已用 {time.time() - t0:5.1f}s",
                flush=True,
            )

    ff.stdin.close()
    ff.wait()

    if best_cover is not None:
        ok, buf = cv2.imencode(".jpg", best_cover, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            with open(base + "_cover.jpg", "wb") as cf:
                cf.write(buf.tobytes())

    # 3. Synthesize muffled <-> clear audio + 2-pass linear loudnorm mux
    if cfg["audio"]["on"] and stereo_clear is not None:
        render_dynamic_audio(stereo_clear, sim.shatter_events, dur, cfg, tmpa, sr=sr)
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
