#!/usr/bin/env python3
"""
DesertGuard-QNX -- Dubai adverse-weather telemetry generator (Phase 1).

Generates a physics-calibrated synthetic dataset for an L4 robotaxi fleet
operating in Dubai extreme heat and sandstorm conditions. The output is a
flat CSV that can be replayed directly as a CAN/ROS2 log: monotonic
nanosecond timestamps, per-vehicle frame counters, fixed feature order and
one row per 10 Hz sensor frame.

Sampling: 10 Hz (dt = 0.1 s), 10,000 frames (~1000 s of driving).

Regimes (label column ``regime``):
    0  NORMAL                  Jumeirah urban cruise, ambient ~38 C
    1  SANDSTORM_LIDAR_DROP    dust 2.2-5.5 mg/m3, Beer-Lambert LiDAR loss
    2  THERMAL_THROTTLE_50C    50 C ambient, sustained compute load, derate
    3  PERCEPTION_FREEZE       perception pipeline stalls, stale returns

Raw signals (5):
    lidar_drop_pct        0-100     return loss vs clear-air baseline
    cam_dust_glare        0-1       dust veiling + sun glare on camera
    soc_temp_c            30-95     SoC junction temperature
    perception_latency_ms 5-250     end-to-end perception latency
    imu_drift_deg_s       0-5       IMU bias drift

Engineered rolling features (3, 1 s window at 10 Hz):
    dT_dt                 thermal slope, C/s
    dLidar_dt             LiDAR drop rate, %/s
    latency_jitter_ms     rolling latency standard deviation, ms

Physics models used (see code comments for constants):
    * LiDAR: Beer-Lambert extinction, drop = 100 * (1 - exp(-0.55 * dust))
    * Thermal: lumped-capacitance first-order model, tau = 10 s, with a
      derate hysteresis at 86 C / 80 C (load * 0.55 when throttled)
    * Latency: additive pipeline stages (LiDAR cleanup, glare ISP,
      thermal derate penalty, perception stall)
    * Rolling features are computed per episode, never across run borders.

Usage:
    python3 ml/generate_dubai_telemetry.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
SEED = 20260401
N_SAMPLES = 10_000
FS_HZ = 10.0
DT_S = 1.0 / FS_HZ
ROLL_WINDOW = 10  # 1.0 s rolling window at 10 Hz

# Lumped-capacitance SoC thermal model.
TAU_S = 10.0                 # thermal time constant, seconds
THROTTLE_ON_C = 86.0         # derate engages
THROTTLE_OFF_C = 80.0        # derate releases (hysteresis)
THROTTLE_LOAD_FACTOR = 0.55  # compute load multiplier while derated

# 10 Hz in nanoseconds.
DT_NS = 100_000_000

REGIME_NAMES = {
    0: "NORMAL",
    1: "SANDSTORM_LIDAR_DROP",
    2: "THERMAL_THROTTLE_50C",
    3: "PERCEPTION_FREEZE",
}

RUN_LENGTHS = {0: (220, 340), 1: (360, 480), 2: (480, 620), 3: (360, 500)}

FEATURES = [
    "lidar_drop_pct",
    "cam_dust_glare",
    "soc_temp_c",
    "perception_latency_ms",
    "imu_drift_deg_s",
    "dT_dt",
    "dLidar_dt",
    "latency_jitter_ms",
]

COLUMNS = [
    "timestamp_ns",
    "vehicle_id",
    "run_id",
    "frame_seq",
    "regime",
    "regime_name",
    "ambient_temp_c",
    "dust_mg_m3",
    "speed_kph",
] + FEATURES


# --------------------------------------------------------------------------
# Regime definitions
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Regime:
    """Latent operating point of one regime."""

    name: str
    ambient_c: tuple[float, float]
    dust_mg_m3: tuple[float, float]
    load: float                  # relative compute load
    speed_kph: tuple[float, float]
    freeze: float = 0.0          # perception-stall intensity multiplier


REGIMES = {
    0: Regime("NORMAL", (36.0, 42.0), (0.02, 0.09), 0.55, (25.0, 55.0)),
    1: Regime("SANDSTORM_LIDAR_DROP", (40.0, 46.0), (2.20, 5.50), 0.80, (10.0, 25.0)),
    2: Regime("THERMAL_THROTTLE_50C", (48.0, 52.0), (0.04, 0.12), 1.70, (35.0, 65.0)),
    3: Regime("PERCEPTION_FREEZE", (36.0, 44.0), (0.06, 0.25), 0.80, (15.0, 35.0), 1.0),
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Gaussian AR(1) noise, used for smooth physical drift."""
    eps = rng.normal(0.0, sigma, n)
    out = np.empty(n)
    out[0] = eps[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _phase_plan(rng: np.random.Generator, regime_id: int, n: int) -> np.ndarray:
    """Build the latent intensity envelope for one episode.

    Layout: NORMAL lead-in -> ramp -> fault hold -> recovery. The envelope
    drives the physics; labels are derived afterwards from the latent state
    (dust concentration, derate band, stall intensity).
    """
    if regime_id == 0:
        return np.zeros(n)

    pre = int(rng.integers(30, 61))    # 3-6 s
    ramp = int(rng.integers(20, 51))   # 2-5 s
    post = int(rng.integers(30, 61))   # 3-6 s
    hold = n - pre - ramp - post
    if hold < 150:
        raise ValueError(f"episode too short for regime {regime_id}: hold={hold}")

    intensity = np.zeros(n)
    intensity[pre:pre + ramp] = np.linspace(0.0, 1.0, ramp, endpoint=False)
    intensity[pre + ramp:pre + ramp + hold] = 1.0
    intensity[pre + ramp + hold:] = np.linspace(1.0, 0.0, post, endpoint=False)
    return intensity


# --------------------------------------------------------------------------
# Per-episode simulation
# --------------------------------------------------------------------------
def simulate_run(
    rng: np.random.Generator,
    run_id: int,
    vehicle_id: int,
    regime_id: int,
    n: int,
    t0_ns: int,
    frame_start: int,
) -> dict:
    """Simulate one driving episode at 10 Hz and return a column dict."""
    cfg = REGIMES[regime_id]
    normal = REGIMES[0]
    intensity = _phase_plan(rng, regime_id, n)

    # ---- latent environment -------------------------------------------
    dust_n = float(rng.uniform(*normal.dust_mg_m3))
    dust_t = float(rng.uniform(*cfg.dust_mg_m3))
    dust = dust_n + (dust_t - dust_n) * intensity + _ar1(rng, n, 0.90, 0.04)
    dust = np.clip(dust, 0.01, 8.0)

    amb_n = float(rng.uniform(*normal.ambient_c))
    amb_t = float(rng.uniform(*cfg.ambient_c))
    ambient = amb_n + (amb_t - amb_n) * intensity + _ar1(rng, n, 0.95, 0.12)
    ambient = np.clip(ambient, 30.0, 55.0)

    load = normal.load + (cfg.load - normal.load) * intensity

    spd_n = float(rng.uniform(*normal.speed_kph))
    spd_t = float(rng.uniform(*cfg.speed_kph))
    speed = spd_n + (spd_t - spd_n) * intensity + _ar1(rng, n, 0.90, 1.5)
    speed = np.clip(speed, 0.0, 120.0)

    freeze_i = cfg.freeze * intensity

    # ---- SoC thermal model (first-order, derate hysteresis) -----------
    soc = np.empty(n)
    soc[0] = 51.75 + float(rng.normal(0.0, 2.0))  # normal equilibrium ~52 C
    throttled = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if soc[i - 1] >= THROTTLE_ON_C:
            throttled[i] = True
        elif soc[i - 1] <= THROTTLE_OFF_C:
            throttled[i] = False
        else:
            throttled[i] = throttled[i - 1]
        load_eff = load[i - 1] * (THROTTLE_LOAD_FACTOR if throttled[i] else 1.0)
        t_eq = ambient[i - 1] + 25.0 * load_eff + 2.5 * dust[i - 1]
        soc[i] = soc[i - 1] + DT_S * (t_eq - soc[i - 1]) / TAU_S
        soc[i] += float(rng.normal(0.0, 0.01))
        soc[i] = min(soc[i], 95.0)

    # ---- LiDAR: Beer-Lambert extinction + stale-return loss ----------
    lidar = 100.0 * (1.0 - np.exp(-0.55 * dust)) + 22.0 * freeze_i
    lidar += rng.normal(0.0, 1.5, n)
    lidar = np.clip(lidar, 0.0, 100.0)

    # ---- Camera: dust veiling + sun glare -----------------------------
    sun = np.clip(_ar1(rng, n, 0.95, 0.06), 0.0, 0.5)
    glare = 0.03 + 0.16 * dust + 0.10 * sun + rng.normal(0.0, 0.02, n)
    glare = np.clip(glare, 0.0, 1.0)

    # ---- Perception latency: additive pipeline stages -----------------
    thermal_pen = np.where(throttled, 45.0, 0.0)
    thermal_pen += np.clip((soc - 75.0) * 0.6, 0.0, 15.0)

    stall = np.clip(_ar1(rng, n, 0.85, 0.25), 0.0, 1.0)
    freeze_pen = freeze_i * (95.0 + 80.0 * stall)

    latency = 20.0 + 0.85 * lidar + 42.0 * glare + thermal_pen + freeze_pen
    latency += _ar1(rng, n, 0.60, 2.0)

    # Occasional sensor-stack spikes (more frequent during perception freeze).
    spike_p = 0.01 + 0.05 * freeze_i
    spikes = np.where(rng.random(n) < spike_p, rng.uniform(15.0, 50.0, n), 0.0)
    latency += spikes
    latency = np.clip(latency, 5.0, 250.0)

    # ---- IMU drift (dust ingress + thermal bias drift) ----------------
    imu = 0.08 + 0.10 * dust + 0.004 * np.clip(soc - 50.0, 0.0, None)
    imu += _ar1(rng, n, 0.90, 0.015)
    imu = np.clip(imu, 0.0, 5.0)

    # ---- Ground-truth labels from the latent hazard state -------------
    # A frame belongs to a fault regime while the physical driver is still
    # inside its hazard band; this keeps recovery frames labeled correctly.
    labels = np.zeros(n, dtype=np.int8)
    labels[dust >= 1.0] = 1        # sandstorm extinction band
    labels[soc >= 80.0] = 2        # thermal-throttle band (derate 86/80 C)
    labels[freeze_i >= 0.5] = 3    # perception stall band

    # ---- Engineered rolling features (1 s window) ---------------------
    d_t = np.diff(soc, prepend=soc[0]) / DT_S
    dT_dt = pd.Series(d_t).rolling(ROLL_WINDOW, min_periods=1).mean().to_numpy()

    d_l = np.diff(lidar, prepend=lidar[0]) / DT_S
    dLidar_dt = pd.Series(d_l).rolling(ROLL_WINDOW, min_periods=1).mean().to_numpy()

    jitter = (
        pd.Series(latency)
        .rolling(ROLL_WINDOW, min_periods=3)
        .std()
        .fillna(0.0)
        .to_numpy()
    )

    return {
        "timestamp_ns": t0_ns + np.arange(n, dtype=np.int64) * DT_NS,
        "vehicle_id": np.full(n, vehicle_id, dtype=np.int64),
        "run_id": np.full(n, run_id, dtype=np.int64),
        "frame_seq": np.arange(frame_start, frame_start + n, dtype=np.int64),
        "regime": labels.astype(np.int64),
        "ambient_temp_c": ambient,
        "dust_mg_m3": dust,
        "speed_kph": speed,
        "lidar_drop_pct": lidar,
        "cam_dust_glare": glare,
        "soc_temp_c": soc,
        "perception_latency_ms": latency,
        "imu_drift_deg_s": imu,
        "dT_dt": dT_dt,
        "dLidar_dt": dLidar_dt,
        "latency_jitter_ms": jitter,
    }


# --------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------
def _episode_schedule(rng: np.random.Generator) -> list[int]:
    """Shuffled episode plan that guarantees every regime is represented."""
    schedule = [0] * 8 + [1] * 6 + [2] * 5 + [3] * 6
    rng.shuffle(schedule)
    return schedule


def build_dataset(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    t0_ns = 1_700_000_000_000_000_000  # 2023-11-14, arbitrary but monotonic
    run_id = 0
    remaining = n_samples
    frame_counter: defaultdict[int, int] = defaultdict(int)
    schedule = _episode_schedule(rng)

    while remaining > 0:
        regime_id = schedule[run_id % len(schedule)]
        lo, hi = RUN_LENGTHS[regime_id]
        n = int(rng.integers(lo, hi + 1))
        # A fault episode needs room for lead-in, ramp and recovery;
        # if the tail is too short, finish with a normal cruise instead.
        if regime_id != 0 and remaining < lo:
            regime_id, n = 0, remaining
        else:
            n = min(n, remaining)

        vehicle_id = int(rng.integers(0, 8))
        records.append(
            simulate_run(
                rng, run_id, vehicle_id, regime_id, n, t0_ns,
                frame_counter[vehicle_id],
            )
        )
        frame_counter[vehicle_id] += n
        t0_ns += n * DT_NS + int(rng.integers(1_000_000_000, 5_000_000_000))
        run_id += 1
        remaining -= n

    df = pd.concat([pd.DataFrame(r) for r in records], ignore_index=True)
    df["regime_name"] = df["regime"].map(REGIME_NAMES)
    df = df[COLUMNS]
    return df


def validate(df: pd.DataFrame, n_samples: int) -> None:
    if len(df) != n_samples:
        raise AssertionError(f"expected {n_samples} samples, got {len(df)}")
    if df[FEATURES].isna().any().any():
        raise AssertionError("NaN found in feature columns")

    bounds = {
        "lidar_drop_pct": (0.0, 100.0),
        "cam_dust_glare": (0.0, 1.0),
        "soc_temp_c": (30.0, 95.0),
        "perception_latency_ms": (5.0, 250.0),
        "imu_drift_deg_s": (0.0, 5.0),
    }
    for col, (lo, hi) in bounds.items():
        if not df[col].between(lo, hi).all():
            raise AssertionError(f"{col} outside [{lo}, {hi}]")

    if not df["timestamp_ns"].is_monotonic_increasing:
        raise AssertionError("timestamps are not monotonic")
    if df["regime"].nunique() != 4:
        raise AssertionError("expected all 4 regimes in the dataset")


def print_summary(df: pd.DataFrame, path: Path) -> None:
    counts = df["regime"].value_counts().sort_index()
    print("DesertGuard-QNX | Dubai adverse-weather telemetry generator")
    print(f"  output      : {path}")
    print(f"  samples     : {len(df)} @ {FS_HZ:.0f} Hz ({len(df) / FS_HZ:.1f} s of driving)")
    print(f"  episodes    : {df['run_id'].nunique()} across {df['vehicle_id'].nunique()} vehicles")
    print("  regime mix  :")
    for regime_id, count in counts.items():
        pct = 100.0 * count / len(df)
        print(f"    {regime_id} {REGIME_NAMES[regime_id]:<24} {count:6d}  ({pct:5.2f} %)")
    print("  feature ranges:")
    for col in FEATURES:
        print(f"    {col:<22} [{df[col].min():9.3f}, {df[col].max():9.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out_path = Path(__file__).resolve().parent / "dubai_av_telemetry.csv"
    df = build_dataset(args.samples, args.seed)
    validate(df, args.samples)
    df.to_csv(out_path, index=False, float_format="%.6f")
    print_summary(df, out_path)


if __name__ == "__main__":
    main()
