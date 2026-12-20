#!/usr/bin/env python3
"""Planetary Gear Crush — pure-code 2D meshing gear physics + bubble-pop & shatter audio.

Two (or more) planet gears mesh mathematically without slip inside a fixed internal
ring gear. Colored glossy balls drop under gravity, settle into tooth valleys, get
pinched by the orbiting gears to multiply exponentially with glowing sparks and
pentatonic bubble pops, pack the chamber to overpressure with sequential glowing
fracture cracks, and finally shatter the outer metal ring in a radial explosion.

Dependencies: numpy, scipy, opencv-python, ffmpeg (on PATH).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Color palettes (BGR tuples for OpenCV, vibrant glossy candy / neon tones)
# ---------------------------------------------------------------------------
PALETTES = {
    "candy": [
        (145, 245, 110),  # mint green
        (248, 224, 92),   # cyan sky
        (252, 168, 96),   # cornflower blue
        (248, 128, 198),  # orchid purple
        (158, 118, 255),  # coral pink
        (108, 178, 255),  # warm peach
        (96, 236, 255),   # lemon yellow
        (110, 242, 185),  # spring mint
        (225, 152, 255),  # bubblegum
        (255, 206, 130),  # aqua ice
    ],
    "neon": [
        (255, 238, 48),   # electric cyan
        (220, 72, 255),   # hot magenta
        (72, 255, 155),   # laser mint
        (60, 196, 255),   # amber gold
        (255, 118, 82),   # cobalt glow
        (110, 96, 255),   # crimson neon
    ],
    "citrus": [
        (80, 242, 140),
        (72, 228, 255),
        (68, 165, 255),
        (108, 112, 255),
        (196, 248, 96),
        (245, 212, 82),
    ],
}

# G-major pentatonic frequencies across 3 octaves for hypnotic ascending bubble pops
PENTATONIC_HZ = np.array(
    [
        196.00, 220.00, 246.94, 293.66, 329.63,
        392.00, 440.00, 493.88, 587.33, 659.25,
        783.99, 880.00, 987.77, 1174.66,
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Exact periodic trapezoidal gear tooth profile (shared by physics & drawing)
# ---------------------------------------------------------------------------
def tooth_profile_wave(phase_01: np.ndarray | float) -> np.ndarray | float:
    """Return smooth trapezoidal tooth height in [0, 1] for phase in [0, 1).

    0.0 = tooth tip center (phase near 0 or 1) -> returns 1.0
    0.5 = tooth valley center -> returns 0.0
    Trapezoid matches involute-like flat top (width ~0.24), sloped flanks (~0.13 each),
    and flat valley floor (~0.50 -> Wait: 0.24 top + 2*0.14 flank + 0.48 valley?
    Balanced meshing needs top ~0.26, flank ~0.12 each, valley ~0.50 -> top+flank=0.50).
    """
    # Distance from nearest integer (tooth tip center at 0.0 / 1.0)
    d = np.abs(((phase_01 + 0.5) % 1.0) - 0.5)  # in [0, 0.5]
    # d <= 0.14 -> tip (1.0); 0.14 < d < 0.28 -> linear flank; d >= 0.28 -> valley (0.0)
    w = (0.28 - d) / 0.14
    return np.clip(w, 0.0, 1.0)


def ring_inner_radius(alpha: np.ndarray, n_ring: int, r_root: float, r_tip: float) -> np.ndarray:
    """Exact inner wall radius of outer internal ring gear at angle alpha.

    Tooth tips point INWARD (smaller radius = r_tip) at alpha = k * 2pi / n_ring.
    Tooth valleys sit OUTWARD (larger radius = r_root) at alpha = (k + 0.5) * 2pi / n_ring.
    """
    phase = (alpha * (n_ring / (2.0 * math.pi))) % 1.0
    w = tooth_profile_wave(phase)
    return r_root - w * (r_root - r_tip)


def planet_outer_radius(beta: np.ndarray, n_planet: int, r_root: float, r_tip: float) -> np.ndarray:
    """Exact outer surface radius of planet gear at local angle beta.

    Tooth tips point OUTWARD (larger radius = r_tip) at beta = k * 2pi / n_planet.
    """
    phase = (beta * (n_planet / (2.0 * math.pi))) % 1.0
    w = tooth_profile_wave(phase)
    return r_root + w * (r_tip - r_root)


def gear_polygon_pts(
    cx: float,
    cy: float,
    n_teeth: int,
    r_root: float,
    r_tip: float,
    internal: bool = False,
    samples_per_tooth: int = 16,
) -> np.ndarray:
    """Build crisp polygon vertices for a gear contour."""
    total = n_teeth * samples_per_tooth
    angles = np.linspace(0.0, 2.0 * math.pi, total, endpoint=False)
    if internal:
        radii = ring_inner_radius(angles, n_teeth, r_root, r_tip)
    else:
        radii = planet_outer_radius(angles, n_teeth, r_root, r_tip)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    return np.stack([xs, ys], axis=1).astype(np.int32)


# ---------------------------------------------------------------------------
# High-craft metallic sprite pre-rendering (2x supersampled RGBA)
# ---------------------------------------------------------------------------
def make_metallic_bg(size: int, dark_chrome: bool = False) -> np.ndarray:
    """Create brushed diagonal steel metallic texture (BGR uint8)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx * 0.72 + yy * 0.69) / max(size, 1)
    # Multi-band specular sheen typical of machined aluminum/steel
    sheen = (
        0.52
        + 0.24 * np.sin(u * 2.0 * math.pi + 0.6)
        + 0.14 * np.cos(u * 4.0 * math.pi - 0.8)
        + 0.08 * np.sin(u * 6.0 * math.pi + 1.2)
    )
    # Fine radial/linear brushed grain
    grain = 0.025 * np.sin((xx * 0.45 - yy * 0.89) * 0.85)
    val = np.clip(sheen + grain, 0.0, 1.0)
    if dark_chrome:
        lo, hi = np.array([58, 54, 52], dtype=np.float32), np.array([175, 168, 162], dtype=np.float32)
    else:
        lo, hi = np.array([128, 122, 118], dtype=np.float32), np.array([242, 237, 232], dtype=np.float32)
    bgr = lo[None, None, :] + val[:, :, None] * (hi - lo)[None, None, :]
    return np.clip(bgr, 0, 255).astype(np.uint8)


def render_outer_ring_sprite(
    n_ring: int,
    r_outer: float,
    r_root: float,
    r_tip: float,
    dark_chrome: bool = False,
    ss: int = 2,
) -> np.ndarray:
    """Pre-render crisp BGRA sprite of the outer internal gear ring."""
    half = int(math.ceil(r_outer)) + 16
    size = half * 2
    hi_size = size * ss
    c = half * ss

    metal = make_metallic_bg(hi_size, dark_chrome=dark_chrome)
    alpha = np.zeros((hi_size, hi_size), dtype=np.uint8)

    # Fill outer circle, subtract inner gear tooth polygon
    cv2.circle(alpha, (c, c), int(round(r_outer * ss)), 255, -1, cv2.LINE_AA)
    inner_pts = gear_polygon_pts(c, c, n_ring, r_root * ss, r_tip * ss, internal=True, samples_per_tooth=20)
    cv2.fillPoly(alpha, [inner_pts], 0, cv2.LINE_AA)

    canvas = np.zeros((hi_size, hi_size, 4), dtype=np.uint8)
    canvas[:, :, :3] = metal
    canvas[:, :, 3] = alpha

    # Subtle outer rim bevel + dark inner tooth outline for razor-sharp contrast
    outline_col = (24, 24, 28, 255) if not dark_chrome else (12, 14, 18, 255)
    rim_hi = (248, 248, 252, 255) if not dark_chrome else (195, 200, 210, 255)
    cv2.circle(canvas, (c, c), int(round((r_outer - 1.5) * ss)), rim_hi, max(2, ss), cv2.LINE_AA)
    cv2.circle(canvas, (c, c), int(round(r_outer * ss)), (45, 48, 54, 255), max(2, ss), cv2.LINE_AA)
    cv2.polylines(canvas, [inner_pts], True, outline_col, max(2, int(1.6 * ss)), cv2.LINE_AA)

    # Inner shadow lip right behind tooth roots
    inner_shadow = gear_polygon_pts(c, c, n_ring, (r_root + 2.5) * ss, (r_tip + 2.5) * ss, internal=True, samples_per_tooth=16)
    cv2.polylines(canvas, [inner_shadow], True, (70, 74, 82, 160), max(1, ss), cv2.LINE_AA)

    # 12 recessed rivets around outer flange
    r_rivet_ring = 0.5 * (r_outer + r_root)
    rivet_r = max(3, int(round(3.6 * ss)))
    for k in range(12):
        ang = k * (2.0 * math.pi / 12.0) - math.pi / 2.0
        rx = int(round(c + r_rivet_ring * ss * math.cos(ang)))
        ry = int(round(c + r_rivet_ring * ss * math.sin(ang)))
        cv2.circle(canvas, (rx, ry), rivet_r + ss, (52, 56, 62, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), rivet_r, (165, 170, 178, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx - ss, ry - ss), max(1, rivet_r // 2), (242, 245, 250, 255), -1, cv2.LINE_AA)

    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def render_planet_gear_sprite(
    n_teeth: int,
    r_root: float,
    r_tip: float,
    dark_chrome: bool = False,
    ss: int = 2,
) -> np.ndarray:
    """Pre-render crisp BGRA sprite of a detailed mechanical planet gear."""
    half = int(math.ceil(r_tip)) + 12
    size = half * 2
    hi_size = size * ss
    c = half * ss

    metal = make_metallic_bg(hi_size, dark_chrome=dark_chrome)
    alpha = np.zeros((hi_size, hi_size), dtype=np.uint8)
    pts = gear_polygon_pts(c, c, n_teeth, r_root * ss, r_tip * ss, internal=False, samples_per_tooth=20)
    cv2.fillPoly(alpha, [pts], 255, cv2.LINE_AA)

    canvas = np.zeros((hi_size, hi_size, 4), dtype=np.uint8)
    canvas[:, :, :3] = metal
    canvas[:, :, 3] = alpha

    # Crisp dark tooth perimeter
    cv2.polylines(canvas, [pts], True, (22, 24, 28, 255), max(2, int(1.6 * ss)), cv2.LINE_AA)

    # Recessed machined groove circle
    r_groove = r_root * 0.68
    cv2.circle(canvas, (c, c), int(round(r_groove * ss)), (82, 86, 94, 220), max(2, int(1.4 * ss)), cv2.LINE_AA)

    # 5 rivets evenly spaced around the web
    r_bolt_circle = r_root * 0.50
    bolt_r = max(2, int(round(max(2.5, r_root * 0.042) * ss)))
    for k in range(5):
        ang = k * (2.0 * math.pi / 5.0) - math.pi / 2.0
        bx = int(round(c + r_bolt_circle * ss * math.cos(ang)))
        by = int(round(c + r_bolt_circle * ss * math.sin(ang)))
        cv2.circle(canvas, (bx, by), bolt_r + ss, (35, 38, 44, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), bolt_r, (145, 150, 158, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx - max(1, ss // 2), by - max(1, ss // 2)), max(1, bolt_r // 2), (238, 242, 248, 255), -1, cv2.LINE_AA)

    # Dark shadowed inner hub bearing collar
    r_hub = r_root * 0.34
    cv2.circle(canvas, (c, c), int(round(r_hub * ss)), (58, 62, 70, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (c, c), int(round(r_hub * ss)), (20, 22, 26, 255), max(2, int(1.5 * ss)), cv2.LINE_AA)

    # Mini internal spline gear inside the hub
    r_spl_tip = r_hub * 0.78
    r_spl_root = r_hub * 0.56
    spl_pts = gear_polygon_pts(c, c, 10, r_spl_root * ss, r_spl_tip * ss, internal=False, samples_per_tooth=12)
    cv2.fillPoly(canvas, [spl_pts], (188, 194, 202, 255), cv2.LINE_AA)
    cv2.polylines(canvas, [spl_pts], True, (24, 26, 30, 255), max(1, ss), cv2.LINE_AA)

    # Center bearing pin
    r_pin = r_hub * 0.34
    cv2.circle(canvas, (c, c), int(round(r_pin * ss)), (32, 36, 42, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (c, c), int(round(r_pin * 0.65 * ss)), (208, 214, 222, 255), -1, cv2.LINE_AA)

    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def make_ball_sprites(palette_bgr: list[tuple[int, int, int]], radius: int, ss: int = 3) -> list[np.ndarray]:
    """Pre-render 3D-shaded glossy candy-bead sprites (BGRA) for blazing fast blitting."""
    pad = 2
    size = (radius + pad) * 2
    hi = size * ss
    c = hi / 2.0
    r_hi = radius * ss

    yy, xx = np.mgrid[0:hi, 0:hi].astype(np.float32)
    dx = (xx - c) / r_hi
    dy = (yy - c) / r_hi
    dist2 = dx * dx + dy * dy
    inside = dist2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - dist2, 0.0, 1.0))

    # Top-left key light + subtle bottom-right rim light
    lx, ly, lz = -0.45, -0.52, 0.72
    diff = np.clip(dx * lx + dy * ly + nz * lz, 0.0, 1.0)
    # Specular highlight
    hx, hy, hz = -0.32, -0.38, 0.87
    spec = np.power(np.clip(dx * hx + dy * hy + nz * hz, 0.0, 1.0), 18.0)
    # Soft rim bounce
    rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.5) * 0.22

    # Smooth anti-aliased alpha edge
    dist = np.sqrt(dist2)
    alpha_hi = np.clip((1.0 - dist) * r_hi + 0.5, 0.0, 1.0) * 255.0

    sprites = []
    for bgr in palette_bgr:
        col = np.array(bgr, dtype=np.float32)
        shaded = col[None, None, :] * (0.42 + 0.68 * diff[:, :, None] + rim[:, :, None])
        shaded += spec[:, :, None] * 175.0
        # Subtle dark border ring for bead separation when tightly packed
        edge_darken = np.where((dist > 0.84) & inside, 0.72, 1.0)
        shaded *= edge_darken[:, :, None]

        bgra = np.zeros((hi, hi, 4), dtype=np.uint8)
        bgra[:, :, :3] = np.clip(shaded, 0, 255).astype(np.uint8)
        bgra[:, :, 3] = alpha_hi.astype(np.uint8)
        sprites.append(cv2.resize(bgra, (size, size), interpolation=cv2.INTER_AREA))
    return sprites


def blit_rgba(dst: np.ndarray, src_bgra: np.ndarray, cx: float, cy: float) -> None:
    """Alpha-composite a BGRA sprite centered at (cx, cy) onto BGR frame dst."""
    h_dst, w_dst = dst.shape[:2]
    sh, sw = src_bgra.shape[:2]
    x0 = int(round(cx - sw * 0.5))
    y0 = int(round(cy - sh * 0.5))
    x1 = x0 + sw
    y1 = y0 + sh

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = sw - max(0, x1 - w_dst)
    sy1 = sh - max(0, y1 - h_dst)
    if sx0 >= sx1 or sy0 >= sy1:
        return

    dx0 = x0 + sx0
    dy0 = y0 + sy0
    dx1 = dx0 + (sx1 - sx0)
    dy1 = dy0 + (sy1 - sy0)

    roi = dst[dy0:dy1, dx0:dx1]
    patch = src_bgra[sy0:sy1, sx0:sx1]
    a = patch[:, :, 3:4].astype(np.uint16)
    inv_a = 255 - a
    blended = (patch[:, :, :3].astype(np.uint16) * a + roi.astype(np.uint16) * inv_a) // 255
    dst[dy0:dy1, dx0:dx1] = blended.astype(np.uint8)


def rotate_bgra(sprite: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate a square BGRA sprite clockwise by angle_rad (screen coords +y down)."""
    h, w = sprite.shape[:2]
    # OpenCV getRotationMatrix2D uses counter-clockwise positive angle in screen coords
    deg = -math.degrees(angle_rad)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), deg, 1.0)
    return cv2.warpAffine(
        sprite, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def slice_ring_into_shards(ring_sprite: np.ndarray, n_shards: int, rng: np.random.Generator) -> list[dict]:
    """Slice outer ring sprite into n_shards jagged curved arc chunks for authentic shatter."""
    h, w = ring_sprite.shape[:2]
    c = w * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yy - c, xx - c)  # [-pi, pi]
    ang = (ang + 2.0 * math.pi) % (2.0 * math.pi)

    boundaries = np.linspace(0.0, 2.0 * math.pi, n_shards + 1)
    # Slight jitter on interior boundaries so shards look organic
    boundaries[1:-1] += rng.uniform(-0.08, 0.08, size=n_shards - 1)
    shards = []
    for i in range(n_shards):
        a0, a1 = boundaries[i], boundaries[i + 1]
        mid_a = 0.5 * (a0 + a1)
        mask = (ang >= a0) & (ang < a1) & (ring_sprite[:, :, 3] > 8)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = ring_sprite[y0:y1, x0:x1].copy()
        crop_mask = mask[y0:y1, x0:x1]
        crop[~crop_mask, 3] = 0
        # Pad to square so rotation never clips corners
        side = int(math.ceil(math.hypot(x1 - x0, y1 - y0))) + 4
        sq = np.zeros((side, side, 4), dtype=np.uint8)
        ox = (side - (x1 - x0)) // 2
        oy = (side - (y1 - y0)) // 2
        sq[oy : oy + (y1 - y0), ox : ox + (x1 - x0)] = crop
        # Shard center offset relative to ring center
        scx = 0.5 * (x0 + x1) - c
        scy = 0.5 * (y0 + y1) - c
        shards.append(
            {
                "sprite": sq,
                "dx": scx,
                "dy": scy,
                "angle": mid_a,
            }
        )
    return shards


def draw_glowing_crack(
    frame: np.ndarray,
    cx: float,
    cy: float,
    r_tip: float,
    r_outer: float,
    angle: float,
    rng_seed: int,
    intensity: float = 1.0,
) -> None:
    """Draw a jagged glowing orange-red & white-core fracture line along the outer ring."""
    rng = np.random.default_rng(rng_seed)
    span = 0.30  # radians tangential crack span along rim
    n_pts = 9
    angs = np.linspace(angle - span * 0.5, angle + span * 0.5, n_pts)
    r_mid = 0.5 * (r_tip + r_outer)
    rad_jitter = rng.uniform(-(r_outer - r_tip) * 0.38, (r_outer - r_tip) * 0.42, size=n_pts)
    radii = r_mid + rad_jitter
    pts = np.stack([cx + radii * np.cos(angs), cy + radii * np.sin(angs)], axis=1).astype(np.int32)

    # Outer fiery orange-red glow
    glow_layer = np.zeros_like(frame)
    cv2.polylines(glow_layer, [pts], False, (28, 92, 255), 11, cv2.LINE_AA)
    # Add 1-2 short radial fork cracks
    mid_idx = n_pts // 2
    fork_ang = angs[mid_idx] + rng.uniform(-0.08, 0.08)
    p0 = pts[mid_idx]
    p1 = (
        int(round(cx + (r_outer + 14) * math.cos(fork_ang))),
        int(round(cy + (r_outer + 14) * math.sin(fork_ang))),
    )
    cv2.line(glow_layer, tuple(p0), p1, (38, 120, 255), 6, cv2.LINE_AA)
    glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), 4.5)
    cv2.addWeighted(frame, 1.0, glow_layer, min(1.3, 0.85 * intensity), 0.0, dst=frame)

    # Sharp orange mid stroke + hot white inner core
    cv2.polylines(frame, [pts], False, (36, 118, 255), 5, cv2.LINE_AA)
    cv2.polylines(frame, [pts], False, (245, 248, 255), 2, cv2.LINE_AA)
    cv2.line(frame, tuple(p0), p1, (245, 248, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Fast spatial-hash 2D rigid-body ball-ball collision solver
# ---------------------------------------------------------------------------
def resolve_ball_collisions(
    pos: np.ndarray,
    vel: np.ndarray,
    r_ball: float,
    restitution: float,
    iterations: int = 6,
) -> np.ndarray:
    """Resolve circle-circle rigid-body overlaps using C++ cKDTree broadphase + multi-pass PBD.

    Querying pairs once at 1.22*diam and relaxing across `iterations` vectorized NumPy passes
    keeps dense 30-layer piles truly incompressible without rebuilding the KDTree each pass.
    Returns per-ball overlap compression metric (used to detect genuine pinch stress).
    """
    n = len(pos)
    pressure = np.zeros(n, dtype=np.float64)
    if n < 2:
        return pressure

    diam = 2.0 * r_ball
    pairs = cKDTree(pos).query_pairs(r=diam * 1.22, output_type="ndarray")
    if len(pairs) == 0:
        return pressure

    ia = pairs[:, 0]
    ib = pairs[:, 1]

    for it in range(iterations):
        dx = pos[ib, 0] - pos[ia, 0]
        dy = pos[ib, 1] - pos[ia, 1]
        dist = np.hypot(dx, dy)
        valid = (dist < diam) & (dist > 1e-6)
        if not np.any(valid):
            break

        ha = ia[valid]
        hb = ib[valid]
        hdist = dist[valid]
        nx = dx[valid] / hdist
        ny = dy[valid] / hdist
        # Firm separation keeps tall gravity stacks rigid & non-overlapping
        overlap = (diam - hdist) * 0.54

        np.add.at(pos[:, 0], ha, -nx * overlap)
        np.add.at(pos[:, 1], ha, -ny * overlap)
        np.add.at(pos[:, 0], hb, nx * overlap)
        np.add.at(pos[:, 1], hb, ny * overlap)

        if it == 0:
            np.add.at(pressure, ha, overlap)
            np.add.at(pressure, hb, overlap)

        # Apply velocity impulse on first two passes so pile doesn't buzz
        if it < 2:
            rvx = vel[hb, 0] - vel[ha, 0]
            rvy = vel[hb, 1] - vel[ha, 1]
            vn = rvx * nx + rvy * ny
            approaching = vn < 0.0
            if np.any(approaching):
                ja = ha[approaching]
                jb = hb[approaching]
                jnx = nx[approaching]
                jny = ny[approaching]
                imp = -(1.0 + restitution) * vn[approaching] * 0.5
                np.add.at(vel[:, 0], ja, -jnx * imp)
                np.add.at(vel[:, 1], ja, -jny * imp)
                np.add.at(vel[:, 0], jb, jnx * imp)
                np.add.at(vel[:, 1], jb, jny * imp)

    return pressure


# ---------------------------------------------------------------------------
# Procedural Audio Engine (98Hz mechanical hum + bubble pops + cracks + shatter)
# ---------------------------------------------------------------------------
def synthesize_audio(
    total_duration: float,
    pop_events: list[tuple[float, float, float]],
    crack_times: list[float],
    shatter_time: float,
    cfg_audio: dict,
    sr: int = 44100,
) -> np.ndarray:
    """Synthesize clean multi-layer physics audio normalized to target LUFS-like level."""
    n_samples = int(math.ceil(total_duration * sr))
    mix = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(42)

    # 1. Subtle 98 Hz mechanical gear motor whir (stops abruptly on shatter!)
    hum_gain = float(cfg_audio.get("hum_gain", 0.045))
    if hum_gain > 0:
        n_hum = min(n_samples, int(shatter_time * sr))
        t_hum = np.arange(n_hum, dtype=np.float64) / sr
        hum = (
            0.70 * np.sin(2.0 * math.pi * 98.0 * t_hum)
            + 0.22 * np.sin(2.0 * math.pi * 196.0 * t_hum)
            + 0.08 * np.sin(2.0 * math.pi * 294.0 * t_hum)
        )
        # Soft tooth-mesh amplitude modulation (~14 Hz subtle flutter)
        hum *= 0.85 + 0.15 * np.sin(2.0 * math.pi * 14.0 * t_hum)
        # Fade in first 0.2s
        fade = min(int(0.2 * sr), n_hum)
        hum[:fade] *= np.linspace(0.0, 1.0, fade)
        mix[:n_hum] += hum * hum_gain

    # 2. Pentatonic upward-chirped water-drop / bubble pops
    pop_gain = float(cfg_audio.get("pop_gain", 0.52))
    if pop_events and pop_gain > 0:
        # Compute local event density in 0.12s buckets to prevent harsh clipping during frenzy
        times_arr = np.array([e[0] for e in pop_events], dtype=np.float64)
        # Pre-generate short bubble template shapes
        dur_pop = 0.055
        n_pop = int(dur_pop * sr)
        t_pop = np.arange(n_pop, dtype=np.float64) / sr
        env_pop = np.sin(np.minimum(1.0, t_pop / 0.004) * (math.pi * 0.5)) * np.exp(-t_pop / 0.014)

        for idx, (t_ev, freq_hz, strength) in enumerate(pop_events):
            start = int(round(t_ev * sr))
            if start < 0 or start >= n_samples:
                continue
            # Local concurrency damping
            lo_i = np.searchsorted(times_arr, t_ev - 0.06)
            hi_i = np.searchsorted(times_arr, t_ev + 0.06)
            density = max(1, hi_i - lo_i)
            amp = pop_gain * strength / math.pow(density, 0.52)

            # Classic bubble chirp: frequency sweeps UP from f0 to ~1.75*f0
            f_inst = freq_hz * (1.0 + 0.78 * (1.0 - np.exp(-t_pop / 0.022)))
            phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
            sig = (np.sin(phase) + 0.18 * np.sin(2.0 * phase)) * env_pop * amp

            end = min(n_samples, start + n_pop)
            mix[start:end] += sig[: end - start]

    # 3. Overpressure metallic/glass stress cracks (6 sharp sequential snaps)
    crack_gain = float(cfg_audio.get("crack_gain", 0.82))
    if crack_times and crack_gain > 0:
        sos_crack = butter(4, [900.0, 6800.0], btype="bandpass", fs=sr, output="sos")
        dur_c = 0.14
        n_c = int(dur_c * sr)
        t_c = np.arange(n_c, dtype=np.float64) / sr
        for ci, ct in enumerate(crack_times):
            start = int(round(ct * sr))
            if start < 0 or start >= n_samples:
                continue
            noise = rng.standard_normal(n_c)
            crisp = sosfilt(sos_crack, noise) * np.exp(-t_c / 0.018)
            thud = np.sin(2.0 * math.pi * (145.0 - 45.0 * t_c / dur_c) * t_c) * np.exp(-t_c / 0.032)
            ring_ping = np.sin(2.0 * math.pi * (1850.0 + ci * 140.0) * t_c) * np.exp(-t_c / 0.040) * 0.22
            sig = (0.75 * crisp + 0.55 * thud + ring_ping) * crack_gain * (0.80 + 0.05 * ci)
            end = min(n_samples, start + n_c)
            mix[start:end] += sig[: end - start]

    # 4. Catastrophic ring shatter explosion (sub-bass boom + metallic/glass shards)
    shatter_gain = float(cfg_audio.get("shatter_gain", 1.05))
    if shatter_gain > 0:
        start = int(round(shatter_time * sr))
        dur_s = min(1.8, total_duration - shatter_time)
        if 0 <= start < n_samples and dur_s > 0.1:
            n_s = min(n_samples - start, int(dur_s * sr))
            t_s = np.arange(n_s, dtype=np.float64) / sr

            # Deep punchy sub-bass drop (92Hz -> 34Hz)
            f_sub = 34.0 + 58.0 * np.exp(-t_s / 0.11)
            sub = np.sin(2.0 * math.pi * np.cumsum(f_sub) / sr) * np.exp(-t_s / 0.24)

            # Mid-high glass & metal shatter burst
            sos_hi = butter(4, [1600.0, 11500.0], btype="bandpass", fs=sr, output="sos")
            raw_noise = rng.standard_normal(n_s)
            shatter_burst = sosfilt(sos_hi, raw_noise) * np.exp(-t_s / 0.28)

            # Scattered tiny falling glass/metal tinks over 0.05..0.95s
            tinks = np.zeros(n_s, dtype=np.float64)
            for _ in range(38):
                toff = int(rng.uniform(0.02, min(0.95, dur_s - 0.08)) * sr)
                tfreq = rng.uniform(2400.0, 7200.0)
                tlen = min(int(0.06 * sr), n_s - toff)
                if tlen > 10:
                    tt = np.arange(tlen, dtype=np.float64) / sr
                    tinks[toff : toff + tlen] += (
                        np.sin(2.0 * math.pi * tfreq * tt) * np.exp(-tt / 0.015) * rng.uniform(0.04, 0.14)
                    )

            boom = (0.95 * sub + 0.85 * shatter_burst + tinks) * shatter_gain
            mix[start : start + n_s] += boom

    # Soft-limit each transient peak cleanly, then normalize to broadcast -14 LUFS loudness
    mix = np.tanh(mix * 1.15) / math.tanh(1.15)
    rms = float(np.sqrt(np.mean(mix * mix)))
    if rms > 1e-6:
        target_rms = 0.172  # lands cleanly around -14.0 to -14.5 LUFS integrated
        gain = target_rms / rms
        mix = np.tanh(mix * gain * 1.08) / math.tanh(1.08) * 0.94

    return (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)


# ---------------------------------------------------------------------------
# Main Simulation & Renderer
# ---------------------------------------------------------------------------
def run_simulation(preset: dict, out_path: str, preview: bool = False) -> dict:
    scale = 0.5 if preview else 1.0
    W = int(round(preset.get("width", 1080) * scale))
    H = int(round(preset.get("height", 1920) * scale))
    fps = 30 if preview else int(preset.get("fps", 60))
    substeps = int(preset.get("substeps", 6))
    dt_frame = 1.0 / fps
    dt = dt_frame / substeps

    seed = int(preset.get("seed", 2026))
    rng = np.random.default_rng(seed)

    # Geometry (defined in canonical 1080x1920 pixel space, scaled by `scale`)
    cx, cy = W * 0.5, H * 0.5
    gear_cfg = preset.get("gears", {})
    n_ring = int(gear_cfg.get("ring_teeth", 56))
    r_pitch = float(gear_cfg.get("ring_pitch_radius", 434.0)) * scale
    mod = 2.0 * r_pitch / n_ring

    r_ring_outer = r_pitch + 1.95 * mod
    r_ring_root = r_pitch + 0.80 * mod
    r_ring_tip = r_pitch - 0.72 * mod

    planets_spec = gear_cfg.get(
        "planets",
        [
            {"teeth": 24, "phase_deg": 180.0},
            {"teeth": 12, "phase_deg": 0.0},
        ],
    )
    planets = []
    for ps in planets_spec:
        nt = int(ps["teeth"])
        rp = mod * nt * 0.5
        planets.append(
            {
                "teeth": nt,
                "r_pitch": rp,
                "r_root": rp - 0.80 * mod,
                "r_tip": rp + 0.72 * mod,
                "r_orbit": r_pitch - rp,
                "phase_offset": math.radians(float(ps.get("phase_deg", 0.0))),
            }
        )

    omega_base = float(gear_cfg.get("orbit_omega", 0.92))  # rad/s clockwise
    theta_init = math.radians(float(gear_cfg.get("initial_angle_deg", -80.0)))

    # Ball & physics parameters
    ball_cfg = preset.get("balls", {})
    r_ball = float(ball_cfg.get("radius", 11.2)) * scale
    gravity = float(preset.get("gravity", 1180.0)) * scale
    restitution = float(ball_cfg.get("restitution", 0.28))
    damping = float(ball_cfg.get("damping", 0.996))

    # Calculate true geometric capacity of the free chamber cavity (including tooth valleys)
    free_area = math.pi * (r_ring_root**2) - sum(math.pi * (p["r_root"] ** 2) for p in planets)
    ball_area = math.pi * (r_ball**2)
    geom_full = int(free_area * float(ball_cfg.get("fill_ratio", 0.95)) / ball_area)
    target_full_balls = int(ball_cfg.get("full_count", geom_full))
    if target_full_balls <= 0:
        target_full_balls = geom_full
    overpressure_cap = int(round(target_full_balls * 1.07))

    # Pacing controls (keeps natural pinch-multiplication while guaranteeing crisp ~30s arc)
    mult_cfg = preset.get("multiply", {})
    cooldown_base = float(mult_cfg.get("cooldown", 0.52))
    max_spawns_per_sec = float(mult_cfg.get("max_spawns_per_sec", 220.0))
    crack_duration = float(preset.get("climax", {}).get("crack_duration", 2.8))
    n_cracks = int(preset.get("climax", {}).get("cracks", 6))
    shatter_tail = float(preset.get("climax", {}).get("shatter_tail", 1.8))
    max_fill_time = float(preset.get("climax", {}).get("max_fill_time", 26.5))

    theme_name = preset.get("palette", "candy")
    palette = PALETTES.get(theme_name, PALETTES["candy"])
    dark_chrome = bool(preset.get("dark_chrome", False))

    # Pre-render all high-craft sprites
    print(f"[planetary_crush] Pre-rendering sprites ({W}x{H} @ {fps}fps, target_full={target_full_balls})...", flush=True)
    ring_sprite = render_outer_ring_sprite(n_ring, r_ring_outer, r_ring_root, r_ring_tip, dark_chrome=dark_chrome, ss=2)
    planet_sprites = [
        render_planet_gear_sprite(p["teeth"], p["r_root"], p["r_tip"], dark_chrome=dark_chrome, ss=2)
        for p in planets
    ]
    ball_sprites = make_ball_sprites(palette, int(round(r_ball)), ss=3)
    ring_shards_tpl = slice_ring_into_shards(ring_sprite, n_shards=14, rng=rng)

    # Dynamic simulation state (pre-allocated numpy arrays for speed)
    cap = overpressure_cap + 64
    pos = np.zeros((cap, 2), dtype=np.float64)
    vel = np.zeros((cap, 2), dtype=np.float64)
    col_idx = np.zeros(cap, dtype=np.int32)
    cooldown = np.zeros(cap, dtype=np.float64)

    # Start with 1 glowing ball dropping from center-upper area into bottom tooth pocket
    n_balls = int(ball_cfg.get("initial_count", 1))
    for i in range(n_balls):
        pos[i] = [cx + rng.uniform(-14.0, 14.0) * scale, cy - 110.0 * scale - i * 2.4 * r_ball]
        vel[i] = [rng.uniform(-25.0, 25.0) * scale, 40.0 * scale]
        col_idx[i] = i % len(palette)
        cooldown[i] = 0.25

    # Sparks particle pool (x, y, vx, vy, life, max_life, col_idx)
    sparks: list[list[float]] = []

    # Audio event logs
    pop_events: list[tuple[float, float, float]] = []
    crack_times: list[float] = []
    crack_specs: list[tuple[float, int]] = []  # (angle, seed)

    # State machine: FILLING -> CRACKING -> SHATTERED
    phase = "FILLING"
    theta = theta_init
    t = 0.0
    crack_start_t = -1.0
    shatter_t = -1.0
    next_crack_idx = 0

    # Shattered rigid-body state for ring shards & detached planet gears
    active_shards: list[dict] = []
    detached_planets: list[dict] = []

    # Prepare crack angles evenly spaced around perimeter with slight jitter
    base_crack_angles = np.linspace(0.0, 2.0 * math.pi, n_cracks, endpoint=False) + rng.uniform(-0.22, 0.22, size=n_cracks)
    rng.shuffle(base_crack_angles)

    # Temporary silent video file path
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="planetary_crush_")
    raw_vid = os.path.join(tmp_dir, "video_only.mp4")
    wav_path = os.path.join(tmp_dir, "audio.wav")

    # Pipe raw BGR frames directly into ffmpeg H.264 encoder for speed & compatibility
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level", "4.2",
        "-pix_fmt", "yuv420p",
        "-crf", "19" if not preview else "23",
        "-preset", "fast" if not preview else "ultrafast",
        "-loglevel", "error",
        raw_vid,
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff_proc.stdin is not None

    cover_saved = False
    cover_frame: np.ndarray | None = None
    frame_idx = 0
    spawn_budget = 0.0
    next_color_cursor = 1

    # Initial drop pop sound when ball 0 first hits the bottom ring
    ball0_landed = False

    print("[planetary_crush] Running 2D physics simulation & rendering frames...")
    while True:
        # Determine instantaneous angular speed (strains & slows during CRACKING)
        if phase == "FILLING":
            omega = omega_base
        elif phase == "CRACKING":
            frac = min(1.0, (t - crack_start_t) / max(crack_duration, 1e-4))
            omega = omega_base * (1.0 - 0.68 * frac)
        else:
            omega = 0.0

        spawn_budget = min(spawn_budget + max_spawns_per_sec * dt_frame, 18.0)

        # ---- Physics substeps ----
        for _ in range(substeps):
            t_sub = t
            t += dt

            if phase in ("FILLING", "CRACKING"):
                theta += omega * dt

                # Active slice of balls
                p_act = pos[:n_balls]
                v_act = vel[:n_balls]
                cd_act = cooldown[:n_balls]
                cd_act[:] = np.maximum(0.0, cd_act - dt)

                # Gravity + gentle air damping
                v_act[:, 1] += gravity * dt
                v_act *= math.pow(damping, 1.0 / substeps)
                p_act += v_act * dt

                # 1) Ball-Ball rigid-body collisions (multi-pass incompressible PBD)
                ball_pressure = resolve_ball_collisions(p_act, v_act, r_ball, restitution, iterations=6)

                # 2) Outer internal ring gear tooth-aware collision
                dx_c = p_act[:, 0] - cx
                dy_c = p_act[:, 1] - cy
                dist_c = np.hypot(dx_c, dy_c)
                alpha = np.arctan2(dy_c, dx_c)
                r_wall = ring_inner_radius(alpha, n_ring, r_ring_root, r_ring_tip)
                max_r = r_wall - r_ball
                hit_ring = dist_c > max_r
                if np.any(hit_ring):
                    idx_r = np.where(hit_ring)[0]
                    # Compute local wall tangent slope dr/dalpha for genuine tooth-flank normal!
                    eps_a = 1e-3
                    dr_da = (
                        ring_inner_radius(alpha[idx_r] + eps_a, n_ring, r_ring_root, r_ring_tip)
                        - ring_inner_radius(alpha[idx_r] - eps_a, n_ring, r_ring_root, r_ring_tip)
                    ) / (2.0 * eps_a)
                    # Outward unit radial & tangential vectors
                    ca = np.cos(alpha[idx_r])
                    sa = np.sin(alpha[idx_r])
                    # Inward normal to curve r(alpha): proportional to (-r * e_r + (dr/da) * e_theta)
                    # e_r = (ca, sa), e_theta = (-sa, ca)
                    rw = np.maximum(r_wall[idx_r], 1.0)
                    nx = -ca - (dr_da / rw) * sa
                    ny = -sa + (dr_da / rw) * ca
                    nlen = np.hypot(nx, ny)
                    nx /= nlen
                    ny /= nlen

                    pen = dist_c[idx_r] - max_r[idx_r]
                    # Push inward radially so ball never leaks outside ring
                    p_act[idx_r, 0] -= ca * pen
                    p_act[idx_r, 1] -= sa * pen

                    vn = v_act[idx_r, 0] * nx + v_act[idx_r, 1] * ny
                    moving_out = vn < 0.0
                    if np.any(moving_out):
                        mo = idx_r[moving_out]
                        mnx, mny, mvn = nx[moving_out], ny[moving_out], vn[moving_out]
                        v_act[mo, 0] -= (1.0 + restitution) * mvn * mnx
                        v_act[mo, 1] -= (1.0 + restitution) * mvn * mny
                        # Subtle wall friction
                        v_act[mo] *= 0.992

                        if not ball0_landed and len(mo) > 0 and n_balls == 1 and abs(mvn[0]) > 120 * scale:
                            ball0_landed = True
                            pop_events.append((t_sub, 145.0, 0.55))

                # 3) Planet gear meshing collisions + genuine pinch-multiplication detection
                hit_gear = np.zeros(n_balls, dtype=bool)
                gear_push_dir = np.zeros((n_balls, 2), dtype=np.float64)

                for p_spec in planets:
                    th_p = theta + p_spec["phase_offset"]
                    px = cx + p_spec["r_orbit"] * math.cos(th_p)
                    py = cy + p_spec["r_orbit"] * math.sin(th_p)
                    # Exact no-slip planet self-rotation angle
                    phi_p = -((n_ring - p_spec["teeth"]) / p_spec["teeth"]) * th_p + (math.pi / p_spec["teeth"])
                    omega_spin = -((n_ring - p_spec["teeth"]) / p_spec["teeth"]) * omega
                    # Instantaneous orbital velocity of planet center
                    vpx = -p_spec["r_orbit"] * math.sin(th_p) * omega
                    vpy = p_spec["r_orbit"] * math.cos(th_p) * omega

                    gx = p_act[:, 0] - px
                    gy = p_act[:, 1] - py
                    dg = np.hypot(gx, gy)
                    # Fast broad-phase culling
                    broad = dg < (p_spec["r_tip"] + r_ball + 2.0)
                    if not np.any(broad):
                        continue
                    bi = np.where(broad)[0]
                    beta = np.arctan2(gy[bi], gx[bi]) - phi_p
                    r_g = planet_outer_radius(beta, p_spec["teeth"], p_spec["r_root"], p_spec["r_tip"])
                    min_dg = r_g + r_ball
                    hit_loc = dg[bi] < min_dg
                    if not np.any(hit_loc):
                        continue

                    hi = bi[hit_loc]
                    hb = beta[hit_loc]
                    hdg = np.maximum(dg[hi], 1e-5)
                    hpen = min_dg[hit_loc] - hdg

                    # Outward unit normal of planet gear surface (including tooth flanks)
                    eps_b = 1e-3
                    dr_db = (
                        planet_outer_radius(hb + eps_b, p_spec["teeth"], p_spec["r_root"], p_spec["r_tip"])
                        - planet_outer_radius(hb - eps_b, p_spec["teeth"], p_spec["r_root"], p_spec["r_tip"])
                    ) / (2.0 * eps_b)
                    ang_world = hb + phi_p
                    cb = np.cos(ang_world)
                    sb = np.sin(ang_world)
                    rg_val = np.maximum(r_g[hit_loc], 1.0)
                    # Outward normal = (e_r - (dr/db)/r * e_theta)
                    nx = cb + (dr_db / rg_val) * sb
                    ny = sb - (dr_db / rg_val) * cb
                    nlen = np.hypot(nx, ny)
                    nx /= nlen
                    ny /= nlen

                    p_act[hi, 0] += nx * hpen
                    p_act[hi, 1] += ny * hpen

                    # Instantaneous velocity of gear surface at contact point
                    rx_c = p_act[hi, 0] - px
                    ry_c = p_act[hi, 1] - py
                    vgx = vpx - omega_spin * ry_c
                    vgy = vpy + omega_spin * rx_c

                    rvx = v_act[hi, 0] - vgx
                    rvy = v_act[hi, 1] - vgy
                    vn = rvx * nx + rvy * ny
                    imp_mask = vn < 0.0
                    if np.any(imp_mask):
                        im = hi[imp_mask]
                        inx, iny, ivn = nx[imp_mask], ny[imp_mask], vn[imp_mask]
                        v_act[im, 0] -= (1.0 + restitution) * ivn * inx
                        v_act[im, 1] -= (1.0 + restitution) * ivn * iny
                        # Tangential scoop/drag from rotating teeth (carries pile up over top)
                        tx, ty = -iny, inx
                        vt = rvx[imp_mask] * tx + rvy[imp_mask] * ty
                        v_act[im, 0] -= 0.24 * vt * tx
                        v_act[im, 1] -= 0.24 * vt * ty

                    hit_gear[hi] = True
                    gear_push_dir[hi, 0] = nx
                    gear_push_dir[hi, 1] = ny

                # Clamp velocities to sane physical maximum
                spd = np.hypot(v_act[:, 0], v_act[:, 1])
                max_spd = 1450.0 * scale
                over = spd > max_spd
                if np.any(over):
                    v_act[over] *= (max_spd / spd[over])[:, None]

                # 4) Pinch-Trigger Multiplication (FILLING + brief overpressure trickle in early CRACKING)
                allow_spawn = (
                    (phase == "FILLING" and n_balls < target_full_balls)
                    or (phase == "CRACKING" and n_balls < overpressure_cap)
                )
                if allow_spawn and spawn_budget >= 1.0:
                    # A ball multiplies when compressed by a planet gear while trapped against
                    # either the outer ring wall OR dense neighboring balls!
                    near_ring = dist_c > (r_ring_tip - 2.6 * r_ball)
                    pinched = hit_gear & (hit_ring | near_ring | (ball_pressure > 0.45 * scale)) & (cd_act <= 0.0)
                    cand = np.where(pinched)[0]
                    if len(cand) > 0:
                        rng.shuffle(cand)
                        fill_frac = min(1.0, n_balls / max(target_full_balls, 1))
                        # Scale cooldown gently so early passes double cleanly and late fill surges smoothly
                        cd_dyn = cooldown_base * (1.15 - 0.55 * fill_frac)
                        spawn_limit = target_full_balls if phase == "FILLING" else overpressure_cap
                        for pid in cand:
                            if n_balls >= spawn_limit or spawn_budget < 1.0:
                                break
                            # Spawn child ball slightly offset along gear push normal + tangent jitter
                            nx, ny = gear_push_dir[pid]
                            if nx == 0.0 and ny == 0.0:
                                ang_j = rng.uniform(0.0, 2.0 * math.pi)
                                nx, ny = math.cos(ang_j), math.sin(ang_j)
                            tx, ty = -ny, nx
                            side = 1.0 if rng.random() < 0.5 else -1.0
                            child_x = pos[pid, 0] + (nx * 0.8 + tx * side * 1.15) * r_ball
                            child_y = pos[pid, 1] + (ny * 0.8 + ty * side * 1.15) * r_ball
                            # Keep child strictly inside ring
                            cdx, cdy = child_x - cx, child_y - cy
                            cdist = math.hypot(cdx, cdy)
                            if cdist > r_ring_tip - r_ball:
                                s_in = (r_ring_tip - r_ball) / max(cdist, 1e-5)
                                child_x = cx + cdx * s_in
                                child_y = cy + cdy * s_in

                            pos[n_balls] = [child_x, child_y]
                            vel[n_balls] = [
                                vel[pid, 0] + (nx * 140.0 + tx * side * 110.0) * scale,
                                vel[pid, 1] + (ny * 140.0 - 80.0) * scale,
                            ]
                            # Early few balls inherit bright mint/cyan, then cycle vibrant candy colors
                            if n_balls < 4:
                                col_idx[n_balls] = 0
                            else:
                                col_idx[n_balls] = next_color_cursor % len(palette)
                                next_color_cursor += 1

                            cooldown[pid] = cd_dyn * rng.uniform(0.85, 1.25)
                            cooldown[n_balls] = cd_dyn * rng.uniform(0.95, 1.35)
                            n_balls += 1
                            spawn_budget -= 1.0

                            # Emit glowing micro-sparks bursting outward from pinch point
                            if len(sparks) < 260:
                                bgr_c = palette[col_idx[n_balls - 1]]
                                for _ in range(3):
                                    sa_j = math.atan2(pos[pid, 1] - cy, pos[pid, 0] - cx) + rng.uniform(-0.7, 0.7)
                                    sp_v = rng.uniform(90.0, 290.0) * scale
                                    sparks.append(
                                        [
                                            pos[pid, 0],
                                            pos[pid, 1],
                                            math.cos(sa_j) * sp_v,
                                            math.sin(sa_j) * sp_v + 60.0 * scale,
                                            0.0,
                                            rng.uniform(0.35, 0.78),
                                            float(col_idx[n_balls - 1]),
                                        ]
                                    )

                            # Pentatonic bubble pop event climbing in pitch as chamber fills
                            scale_pos = min(
                                len(PENTATONIC_HZ) - 1,
                                int(fill_frac * (len(PENTATONIC_HZ) - 4)) + int(rng.integers(0, 4)),
                            )
                            freq = float(PENTATONIC_HZ[scale_pos]) * rng.uniform(0.985, 1.015)
                            pop_events.append((t_sub, freq, rng.uniform(0.75, 1.0)))

                # Transition FILLING -> CRACKING when chamber is packed (or safety max_fill_time reached)
                if phase == "FILLING" and (n_balls >= target_full_balls or t >= max_fill_time):
                    phase = "CRACKING"
                    crack_start_t = t
                    next_crack_idx = 0
                    print(f"[planetary_crush] Chamber full ({n_balls} balls) at t={t:.2f}s -> CRACKING")

                # Trigger sequential glowing cracks during CRACKING
                if phase == "CRACKING":
                    elapsed_c = t - crack_start_t
                    while next_crack_idx < n_cracks and elapsed_c >= (next_crack_idx + 0.35) * (crack_duration / n_cracks):
                        c_ang = float(base_crack_angles[next_crack_idx])
                        crack_specs.append((c_ang, seed + 1000 + next_crack_idx * 37))
                        crack_times.append(t_sub)
                        # Emit fiery crack sparks at fracture site
                        fx = cx + r_ring_outer * math.cos(c_ang)
                        fy = cy + r_ring_outer * math.sin(c_ang)
                        for _ in range(8):
                            fa = c_ang + rng.uniform(-0.8, 0.8)
                            fv = rng.uniform(180.0, 520.0) * scale
                            sparks.append([fx, fy, math.cos(fa) * fv, math.sin(fa) * fv, 0.0, rng.uniform(0.3, 0.65), -1.0])
                        next_crack_idx += 1

                    # Transition CRACKING -> SHATTERED
                    if elapsed_c >= crack_duration:
                        phase = "SHATTERED"
                        shatter_t = t
                        print(f"[planetary_crush] SHATTER EXPLOSION at t={t:.2f}s!")

                        # Blast all balls radially outward with dramatic 360° rainbow starburst
                        b_dx = pos[:n_balls, 0] - cx
                        b_dy = pos[:n_balls, 1] - cy
                        b_d = np.maximum(np.hypot(b_dx, b_dy), 1.0)
                        ux = b_dx / b_d
                        uy = b_dy / b_d
                        radial_norm = np.clip(b_d / r_pitch, 0.18, 1.12)
                        blast = rng.uniform(540.0, 1180.0, size=n_balls) * scale * (0.48 + 0.65 * radial_norm)
                        vel[:n_balls, 0] = ux * blast + rng.uniform(-160.0, 160.0, size=n_balls) * scale
                        vel[:n_balls, 1] = uy * blast + rng.uniform(-220.0, 140.0, size=n_balls) * scale

                        # Launch outer ring metal shards
                        for tpl in ring_shards_tpl:
                            sa = tpl["angle"]
                            spd_s = rng.uniform(430.0, 820.0) * scale
                            active_shards.append(
                                {
                                    "sprite": tpl["sprite"],
                                    "x": cx + tpl["dx"],
                                    "y": cy + tpl["dy"],
                                    "vx": math.cos(sa) * spd_s + rng.uniform(-90.0, 90.0) * scale,
                                    "vy": math.sin(sa) * spd_s + rng.uniform(-120.0, 80.0) * scale,
                                    "rot": 0.0,
                                    "vrot": rng.uniform(-6.5, 6.5),
                                }
                            )

                        # Detach & blast both planet gears outward
                        for p_spec, p_spr in zip(planets, planet_sprites):
                            th_p = theta + p_spec["phase_offset"]
                            px = cx + p_spec["r_orbit"] * math.cos(th_p)
                            py = cy + p_spec["r_orbit"] * math.sin(th_p)
                            phi_p = -((n_ring - p_spec["teeth"]) / p_spec["teeth"]) * th_p + (math.pi / p_spec["teeth"])
                            spd_g = rng.uniform(380.0, 640.0) * scale
                            detached_planets.append(
                                {
                                    "sprite": p_spr,
                                    "x": px,
                                    "y": py,
                                    "vx": math.cos(th_p) * spd_g,
                                    "vy": math.sin(th_p) * spd_g - 70.0 * scale,
                                    "rot": phi_p,
                                    "vrot": rng.uniform(-5.5, 5.5),
                                }
                            )

            else:
                # SHATTERED free-flight physics (gravity + drag, no outer wall!)
                vel[:n_balls, 1] += gravity * 0.65 * dt
                vel[:n_balls] *= math.pow(0.992, 1.0 / substeps)
                pos[:n_balls] += vel[:n_balls] * dt

                for sh in active_shards:
                    sh["vy"] += gravity * 0.72 * dt
                    sh["x"] += sh["vx"] * dt
                    sh["y"] += sh["vy"] * dt
                    sh["rot"] += sh["vrot"] * dt

                for dp in detached_planets:
                    dp["vy"] += gravity * 0.70 * dt
                    dp["x"] += dp["vx"] * dt
                    dp["y"] += dp["vy"] * dt
                    dp["rot"] += dp["vrot"] * dt

            # Update sparks
            if sparks:
                alive = []
                for sp in sparks:
                    sp[3] += gravity * 0.55 * dt
                    sp[0] += sp[2] * dt
                    sp[1] += sp[3] * dt
                    sp[4] += dt
                    if sp[4] < sp[5]:
                        alive.append(sp)
                sparks = alive

        # ---- Render current frame ----
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # Explosive background flash right after shatter
        if phase == "SHATTERED":
            dt_sh = t - shatter_t
            if dt_sh < 0.55:
                flash = int(round(128.0 * math.exp(-dt_sh / 0.14)))
                frame[:] = (flash, flash, flash)

        # Camera / machine vibration shake during overpressure CRACKING
        shake_x, shake_y = 0.0, 0.0
        if phase == "CRACKING":
            c_prog = min(1.0, (t - crack_start_t) / max(crack_duration, 1e-4))
            amp_sh = (1.5 + 7.5 * (c_prog**1.8)) * scale
            shake_x = rng.uniform(-amp_sh, amp_sh)
            shake_y = rng.uniform(-amp_sh, amp_sh)
        elif phase == "SHATTERED" and (t - shatter_t) < 0.25:
            amp_sh = 10.0 * scale * (1.0 - (t - shatter_t) / 0.25)
            shake_x = rng.uniform(-amp_sh, amp_sh)
            shake_y = rng.uniform(-amp_sh, amp_sh)

        # 1. Draw sparks behind/around machine
        for sp in sparks:
            sx, sy = int(round(sp[0] + shake_x)), int(round(sp[1] + shake_y))
            if 0 <= sx < W and 0 <= sy < H:
                life_frac = 1.0 - sp[4] / sp[5]
                if sp[6] < 0:
                    scol = (int(50 * life_frac), int(145 * life_frac), int(255 * life_frac))
                else:
                    bc = palette[int(sp[6]) % len(palette)]
                    scol = (int(bc[0] * life_frac), int(bc[1] * life_frac), int(bc[2] * life_frac))
                sr_px = max(1, int(round((2.6 if sp[6] < 0 else 2.2) * scale * life_frac)))
                cv2.circle(frame, (sx, sy), sr_px, scol, -1, cv2.LINE_AA)

        # 2. Draw all active glossy balls
        if phase == "SHATTERED" and (t - shatter_t) < 0.48:
            # Subtle radial streak trails during the explosion flash for high-speed punch
            streak_dt = 0.024 * max(0.25, 1.0 - (t - shatter_t) / 0.48)
            for i in range(n_balls):
                bx, by = pos[i, 0] + shake_x, pos[i, 1] + shake_y
                if -30 <= bx < W + 30 and -30 <= by < H + 30:
                    bc = palette[col_idx[i]]
                    p1 = (int(round(bx)), int(round(by)))
                    p0 = (int(round(bx - vel[i, 0] * streak_dt)), int(round(by - vel[i, 1] * streak_dt)))
                    cv2.line(frame, p0, p1, bc, max(2, int(round(r_ball * 1.15))), cv2.LINE_AA)
                    blit_rgba(frame, ball_sprites[col_idx[i]], bx, by)
        else:
            for i in range(n_balls):
                bx, by = pos[i, 0] + shake_x, pos[i, 1] + shake_y
                if -24 <= bx < W + 24 and -24 <= by < H + 24:
                    blit_rgba(frame, ball_sprites[col_idx[i]], bx, by)

        # 3. Draw gears & outer ring (intact vs shattered)
        if phase in ("FILLING", "CRACKING"):
            blit_rgba(frame, ring_sprite, cx + shake_x, cy + shake_y)
            for p_spec, p_spr in zip(planets, planet_sprites):
                th_p = theta + p_spec["phase_offset"]
                px = cx + p_spec["r_orbit"] * math.cos(th_p) + shake_x
                py = cy + p_spec["r_orbit"] * math.sin(th_p) + shake_y
                phi_p = -((n_ring - p_spec["teeth"]) / p_spec["teeth"]) * th_p + (math.pi / p_spec["teeth"])
                rot_spr = rotate_bgra(p_spr, phi_p)
                blit_rgba(frame, rot_spr, px, py)

            # Draw active glowing orange-red fracture cracks on outer ring
            if phase == "CRACKING":
                c_prog = min(1.0, (t - crack_start_t) / max(crack_duration, 1e-4))
                for c_ang, c_seed in crack_specs:
                    draw_glowing_crack(
                        frame,
                        cx + shake_x,
                        cy + shake_y,
                        r_ring_tip,
                        r_ring_outer,
                        c_ang,
                        c_seed,
                        intensity=0.85 + 0.45 * c_prog,
                    )
                # Save dramatic cracking cover frame right near peak pressure
                if not cover_saved and len(crack_specs) >= max(4, n_cracks - 1):
                    cover_frame = frame.copy()
                    cover_saved = True
        else:
            for dp in detached_planets:
                rot_spr = rotate_bgra(dp["sprite"], dp["rot"])
                blit_rgba(frame, rot_spr, dp["x"] + shake_x, dp["y"] + shake_y)
            for sh in active_shards:
                rot_sh = rotate_bgra(sh["sprite"], sh["rot"])
                blit_rgba(frame, rot_sh, sh["x"] + shake_x, sh["y"] + shake_y)

        ff_proc.stdin.write(frame.tobytes())
        frame_idx += 1

        if phase == "SHATTERED" and (t - shatter_t) >= shatter_tail:
            break

    ff_proc.stdin.close()
    ff_proc.wait()
    if ff_proc.returncode != 0:
        raise RuntimeError(f"ffmpeg video encode failed with exit code {ff_proc.returncode}")

    total_dur = frame_idx / fps
    print(
        f"[planetary_crush] Rendered {frame_idx} frames ({total_dur:.2f}s), "
        f"{n_balls} balls, {len(pop_events)} pops, {len(crack_times)} cracks."
    )

    # ---- Synthesize audio & mux ----
    audio_on = bool(preset.get("audio", {}).get("on", True))
    if audio_on:
        pcm = synthesize_audio(
            total_duration=total_dur,
            pop_events=pop_events,
            crack_times=crack_times,
            shatter_time=shatter_t if shatter_t > 0 else total_dur - shatter_tail,
            cfg_audio=preset.get("audio", {}),
            sr=44100,
        )
        wavfile.write(wav_path, 44100, pcm)
        mux_cmd = [
            "ffmpeg", "-y",
            "-i", raw_vid,
            "-i", wav_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            "-loglevel", "error",
            str(out_p),
        ]
        subprocess.run(mux_cmd, check=True)
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_vid, "-c:v", "copy", "-movflags", "+faststart", "-loglevel", "error", str(out_p)],
            check=True,
        )

    # Save cover image safely (Unicode-path safe via cv2.imencode)
    if cover_frame is not None:
        cover_path = out_p.with_name(f"{out_p.stem}_cover.jpg")
        ok, buf = cv2.imencode(".jpg", cover_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if ok:
            cover_path.write_bytes(buf.tobytes())

    # Cleanup temp files
    for fp in (raw_vid, wav_path):
        if os.path.exists(fp):
            os.remove(fp)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    return {
        "output": str(out_p),
        "duration": round(total_dur, 2),
        "frames": frame_idx,
        "resolution": f"{W}x{H}",
        "fps": fps,
        "balls": n_balls,
        "pops": len(pop_events),
        "shatter_time": round(shatter_t, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Planetary Gear Crush physics simulation renderer")
    parser.add_argument("preset", help="Path to JSON preset file")
    parser.add_argument("-o", "--output", required=True, help="Output MP4 path")
    parser.add_argument("--preview", action="store_true", help="Fast half-res 30fps preview")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--palette", choices=list(PALETTES.keys()), default=None, help="Override color palette")
    args = parser.parse_args()

    with open(args.preset, "r", encoding="utf-8") as f:
        preset = json.load(f)
    if args.seed is not None:
        preset["seed"] = args.seed
    if args.palette is not None:
        preset["palette"] = args.palette

    info = run_simulation(preset, args.output, preview=args.preview)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
