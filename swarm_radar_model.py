from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize

    HAS_SCIPY = True
except ImportError:  # pragma: no cover
    minimize = None
    HAS_SCIPY = False

C0 = 3.0e8  # Speed of light in vacuum (m/s)

__all__ = [
    "C0",
    "HAS_SCIPY",
    "compute_hpbw_deg",
    "compute_band_pattern",
    "optimize_swarm_positions_scipy",
    "simulate_distributed_radar_doppler",
    "simulate_dual_band_swarm",
    "run_monte_carlo_jitter",
]


def _array_factor_db(
    positions_m: np.ndarray,
    freq_ghz: float,
    steer_deg: float,
    angles_deg: np.ndarray,
    phase_noise: np.ndarray | None = None,
) -> np.ndarray:
    """Compute normalized Array Factor in dB for a 1D array of node positions."""
    pos = np.asarray(positions_m, dtype=float)
    theta = np.deg2rad(angles_deg)
    theta0 = np.deg2rad(float(steer_deg))
    wavelength = C0 / (max(float(freq_ghz), 1e-6) * 1e9)
    k = 2.0 * np.pi / wavelength

    noise = np.zeros_like(pos, dtype=float) if phase_noise is None else np.asarray(phase_noise, dtype=float)
    weights = np.exp(1j * (k * pos * np.sin(theta0) + noise))
    steering = np.exp(-1j * k * np.outer(np.sin(theta), pos))
    af = np.abs(steering @ weights)
    af_max = max(float(np.max(af)), 1e-12)
    return 20.0 * np.log10(np.maximum(af / af_max, 1e-6))


def compute_hpbw_deg(angles_deg: np.ndarray, pattern_db: np.ndarray, steer_deg: float) -> float:
    """Estimate -3 dB beamwidth around the steering lobe with boundary guards."""
    angles = np.asarray(angles_deg, dtype=float)
    pattern = np.asarray(pattern_db, dtype=float)
    if angles.size == 0 or pattern.size != angles.size:
        return float("nan")

    main_mask = np.abs(angles - float(steer_deg)) <= 25.0
    if not np.any(main_mask):
        return float("nan")

    sub_angles = angles[main_mask]
    sub_db = pattern[main_mask]
    peak_idx = int(np.argmax(sub_db))
    peak_db = float(sub_db[peak_idx])

    if not np.isfinite(peak_db) or peak_db < -15.0:
        return float("nan")

    target_db = peak_db - 3.0

    left_angle = float(sub_angles[0])
    found_left = False
    for i in range(peak_idx, 0, -1):
        if sub_db[i - 1] <= target_db <= sub_db[i]:
            denom = float(sub_db[i] - sub_db[i - 1])
            frac = 0.0 if abs(denom) < 1e-12 else (target_db - float(sub_db[i - 1])) / denom
            left_angle = float(sub_angles[i - 1] + frac * (sub_angles[i] - sub_angles[i - 1]))
            found_left = True
            break

    right_angle = float(sub_angles[-1])
    found_right = False
    for i in range(peak_idx, sub_db.size - 1):
        if sub_db[i + 1] <= target_db <= sub_db[i]:
            denom = float(sub_db[i] - sub_db[i + 1])
            frac = 0.0 if abs(denom) < 1e-12 else (target_db - float(sub_db[i + 1])) / denom
            right_angle = float(sub_angles[i + 1] + frac * (sub_angles[i] - sub_angles[i + 1]))
            found_right = True
            break

    if not (found_left and found_right):
        above_3db = sub_angles[sub_db >= target_db]
        if above_3db.size < 2:
            return float("nan")
        return float(above_3db[-1] - above_3db[0])

    width = float(right_angle - left_angle)
    return width if width > 0.0 else float("nan")


def compute_band_pattern(
    positions_m: np.ndarray,
    nominal_m: np.ndarray,
    freq_ghz: float,
    steer_deg: float,
    snr_db: float,
    rng: np.random.Generator,
) -> dict:
    """Compute nominal vs. jittered Array Factor diagnostics for a single RF band."""
    angles_deg = np.linspace(-90.0, 90.0, 721)
    pos = np.asarray(positions_m, dtype=float)
    nom = np.asarray(nominal_m, dtype=float)

    wavelength = C0 / (max(float(freq_ghz), 1e-6) * 1e9)
    af_nom_db = _array_factor_db(nom, freq_ghz, steer_deg, angles_deg)

    noise_sigma = 10.0 ** (-float(snr_db) / 20.0)
    phase_noise = rng.normal(0.0, noise_sigma * 0.25, size=pos.size)
    af_act_db = _array_factor_db(pos, freq_ghz, steer_deg, angles_deg, phase_noise=phase_noise)

    sl_mask = np.abs(angles_deg - float(steer_deg)) > 25.0
    psl_db = float(np.max(af_act_db[sl_mask])) if np.any(sl_mask) else float("nan")
    psl_nom_db = float(np.max(af_nom_db[sl_mask])) if np.any(sl_mask) else float("nan")

    hpbw_deg = compute_hpbw_deg(angles_deg, af_act_db, float(steer_deg))
    range_index = (10.0 / max(float(freq_ghz), 0.5)) ** 0.35 * (1.0 + 0.03 * float(snr_db))

    return {
        "angles_deg": angles_deg,
        "af_nom_db": af_nom_db,
        "af_act_db": af_act_db,
        "psl_db": psl_db,
        "psl_nom_db": psl_nom_db,
        "hpbw_deg": hpbw_deg,
        "wavelength_m": float(wavelength),
        "range_index": float(range_index),
    }


def optimize_swarm_positions_scipy(
    nominal_m: np.ndarray,
    jittered_m: np.ndarray,
    high_freq_ghz: float,
    steer_deg: float,
    max_shift_m: float = 0.04,
    mainlobe_guard_deg: float = 25.0,
    maxiter: int = 120,
) -> dict:
    """Optimize swarm node positions with SciPy to reduce high-band PSL under jitter."""
    nom = np.asarray(nominal_m, dtype=float)
    x0 = np.asarray(jittered_m, dtype=float)
    angles_deg = np.linspace(-90.0, 90.0, 361)
    sl_mask = np.abs(angles_deg - float(steer_deg)) > float(mainlobe_guard_deg)
    main_mask = ~sl_mask

    psl_before = float(np.max(_array_factor_db(x0, high_freq_ghz, steer_deg, angles_deg)[sl_mask]))

    def objective(pos: np.ndarray) -> float:
        af_db = _array_factor_db(pos, high_freq_ghz, steer_deg, angles_deg)
        psl = float(np.max(af_db[sl_mask])) if np.any(sl_mask) else 0.0
        peak_angle = float(angles_deg[int(np.argmax(af_db))])
        steer_penalty = 0.5 * max(0.0, abs(peak_angle - float(steer_deg)) - 8.0)
        shift_penalty = 15.0 * float(np.mean(np.maximum(0.0, np.abs(pos - nom) - float(max_shift_m)) ** 2))
        main_drop = max(0.0, -float(np.max(af_db[main_mask]))) if np.any(main_mask) else 0.0
        return psl + steer_penalty + shift_penalty + 2.0 * main_drop

    bounds = [(float(p - max_shift_m), float(p + max_shift_m)) for p in nom]
    clipped_x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

    if HAS_SCIPY and minimize is not None:
        res = minimize(
            objective,
            x0=clipped_x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-3, "xtol": 1e-4},
        )
        x_opt = np.asarray(res.x, dtype=float)
        success = bool(res.success)
        solver = "scipy.optimize.minimize (Powell)"
        message = str(res.message)
    else:  # pragma: no cover
        rng = np.random.default_rng(42)
        best_x = clipped_x0.copy()
        best_val = objective(best_x)
        for _ in range(int(maxiter) * 4):
            cand = np.clip(
                best_x + rng.normal(0.0, max_shift_m * 0.15, size=nom.shape),
                [b[0] for b in bounds],
                [b[1] for b in bounds],
            )
            val = objective(cand)
            if val < best_val:
                best_val = val
                best_x = cand
        x_opt = best_x
        success = True
        solver = "numpy-fallback"
        message = "SciPy unavailable; used bounded random local search."

    psl_after = float(np.max(_array_factor_db(x_opt, high_freq_ghz, steer_deg, angles_deg)[sl_mask]))
    delta_m = x_opt - x0

    return {
        "optimized_m": x_opt,
        "delta_m": delta_m,
        "psl_before_db": psl_before,
        "psl_after_db": psl_after,
        "psl_improvement_db": float(psl_before - psl_after),
        "max_abs_shift_from_nominal_m": float(np.max(np.abs(x_opt - nom))),
        "success": success,
        "solver": solver,
        "message": message,
    }


def simulate_distributed_radar_doppler(
    positions_m: np.ndarray,
    freq_ghz: float,
    target_range_m: float = 1500.0,
    target_angle_deg: float = 15.0,
    target_velocity_mps: float = 18.0,
    tx_power_w: float = 5.0,
    rcs_m2: float = 1.5,
    noise_temp_k: float = 290.0,
    bandwidth_mhz: float = 20.0,
    dwell_time_s: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Lightweight coherent distributed radar + Doppler diagnostic.
    Uses a simplified bistatic/multistatic range-power proxy relative to a central
    reference receiver (tx -> target -> rx_i), NOT a full Maxwell/MoM/FEM solver.
    """
    rng = np.random.default_rng(int(seed))
    pos = np.asarray(positions_m, dtype=float)
    n_nodes = max(int(pos.size), 1)

    wavelength = C0 / (max(float(freq_ghz), 1e-6) * 1e9)
    theta_t = np.deg2rad(float(target_angle_deg))

    centroid = float(np.mean(pos)) if pos.size else 0.0
    range_offsets = (pos - centroid) * np.sin(theta_t)
    rx_ranges = np.maximum(float(target_range_m) + range_offsets, 10.0)

    v_rad = float(target_velocity_mps) * np.cos(theta_t)
    doppler_hz = 2.0 * v_rad / wavelength
    doppler_spread_hz = float(np.std(rng.normal(0.0, 0.8, size=n_nodes)))

    boltzmann = 1.38e-23
    noise_power_w = boltzmann * float(noise_temp_k) * (float(bandwidth_mhz) * 1e6)
    gain_proxy = 1.0
    tx_term = (float(tx_power_w) * gain_proxy * float(rcs_m2) * (wavelength ** 2)) / (
        (4.0 * np.pi) ** 3 * (max(float(target_range_m), 1.0) ** 4)
    )
    phase_err = rng.normal(0.0, 0.15, size=n_nodes)
    coherent_factor = float(np.abs(np.mean(np.exp(1j * phase_err))) ** 2 * n_nodes)

    snr_linear = max((tx_term * coherent_factor) / max(noise_power_w, 1e-30), 1e-12)
    snr_db = float(10.0 * np.log10(snr_linear))

    vel_res_mps = float(wavelength / max(2.0 * float(dwell_time_s), 1e-6))

    vel_axis = np.linspace(-60.0, 60.0, 241)
    freq_axis = 2.0 * vel_axis / wavelength
    rx_phases = np.exp(-1j * 4.0 * np.pi * rx_ranges / wavelength + 1j * phase_err)
    spectrum = np.exp(-0.5 * ((freq_axis - doppler_hz) / max(abs(doppler_hz) * 0.08 + 5.0, 1.0)) ** 2)
    noise_floor = np.abs(rng.normal(0.0, 0.02, size=freq_axis.size)) + 1e-3
    spectrum = beam_coh * spectrum + noise_floor
    spectrum_db = 20.0 * np.log10(np.maximum(spectrum / max(float(np.max(spectrum)), 1e-12), 1e-4))
    spectrum = beam_coh * spectrum + noise_floor
    spectrum_db = 20.0 * np.log10(np.maximum(spectrum / max(float(np.max(spectrum)), 1e-12), 1e-4))
    return {
        "wavelength_m": float(wavelength),
        "doppler_hz": float(doppler_hz),
        "doppler_spread_hz": doppler_spread_hz,
        "velocity_resolution_mps": vel_res_mps,
        "distributed_snr_db": snr_db,
        "coherent_combining_gain_linear": coherent_factor,
        "vel_axis_mps": vel_axis,
        "spectrum_db": spectrum_db,
    }


def simulate_dual_band_swarm(
    n_drones: int,
    base_spacing_m: float,
    jitter_std_m: float,
    steer_deg: float,
    low_freq_ghz: float,
    high_freq_ghz: float,
    low_snr_db: float,
    high_snr_db: float,
    seed: int,
):
    """Simulate snapshot low-band and high-band swarm patterns and a fused diagnostic."""
    rng = np.random.default_rng(int(seed))
    x_nom = np.arange(int(n_drones), dtype=float) * float(base_spacing_m)
    x_nom -= np.mean(x_nom)
    x_act = x_nom + rng.normal(0.0, float(jitter_std_m), size=int(n_drones))

    low = compute_band_pattern(x_act, x_nom, low_freq_ghz, steer_deg, low_snr_db, rng)
    high = compute_band_pattern(x_act, x_nom, high_freq_ghz, steer_deg, high_snr_db, rng)

    low_lin = 10.0 ** (low["af_act_db"] / 20.0)
    high_lin = 10.0 ** (high["af_act_db"] / 20.0)
    fused_lin = 0.45 * low_lin + 0.55 * high_lin
    fused_db = 20.0 * np.log10(np.maximum(fused_lin / max(float(np.max(fused_lin)), 1e-12), 1e-6))

    low_hpbw = low["hpbw_deg"] if np.isfinite(low["hpbw_deg"]) else 25.0
    high_hpbw = high["hpbw_deg"] if np.isfinite(high["hpbw_deg"]) else 25.0
    sharpness_gain = low_hpbw / max(high_hpbw, 0.2)
    sl_margin = -0.5 * (low["psl_db"] + high["psl_db"])
    fusion_score = float(np.clip(0.6 * sharpness_gain + 0.04 * sl_margin, 0.0, 100.0))

    return x_nom, x_act, low, high, fused_db, fusion_score


def run_monte_carlo_jitter(
    n_drones: int,
    base_spacing_m: float,
    max_jitter_m: float,
    n_jitter_steps: int,
    n_trials: int,
    steer_deg: float,
    low_freq_ghz: float,
    high_freq_ghz: float,
    low_snr_db: float,
    high_snr_db: float,
    max_pointing_err_deg: float,
    max_psl_db: float,
    seed: int,
) -> pd.DataFrame:
    """Run a vectorized Monte Carlo sweep over positional jitter for low/high bands."""
    rng = np.random.default_rng(int(seed))
    angles_deg = np.linspace(-90.0, 90.0, 361)
    sin_theta = np.sin(np.deg2rad(angles_deg))
    sin_steer = np.sin(np.deg2rad(float(steer_deg)))
    sl_mask = np.abs(angles_deg - float(steer_deg)) > 25.0

    x_nom = np.arange(int(n_drones), dtype=float) * float(base_spacing_m)
    x_nom -= np.mean(x_nom)

    jitter_grid = np.linspace(0.0, float(max_jitter_m), int(n_jitter_steps))
    rows = []

    def eval_band(x_pos: np.ndarray, freq_ghz: float, snr_db: float):
        lam = C0 / (max(float(freq_ghz), 1e-6) * 1e9)
        k = 2.0 * np.pi / lam
        noise_sigma = 10.0 ** (-float(snr_db) / 20.0)
        phase_noise = rng.normal(0.0, noise_sigma * 0.25, size=(int(n_trials), int(n_drones)))
        weights = np.exp(1j * (k * x_pos * sin_steer + phase_noise))  # (T, N)
        steering = np.exp(-1j * k * x_pos[:, None, :] * sin_theta[None, :, None])  # (T, A, N)
        af = np.abs(np.einsum("tn,tan->ta", weights, steering))
        af_max = np.maximum(np.max(af, axis=1, keepdims=True), 1e-12)
        af_db = 20.0 * np.log10(np.maximum(af / af_max, 1e-6))

        peak_idx = np.argmax(af_db, axis=1)
        pointing_err = np.abs(angles_deg[peak_idx] - float(steer_deg))
        psl = np.max(af_db[:, sl_mask], axis=1) if np.any(sl_mask) else np.zeros(int(n_trials))
        success = (pointing_err <= float(max_pointing_err_deg)) & (psl <= float(max_psl_db))
        return float(np.mean(success) * 100.0), float(np.mean(pointing_err)), float(np.mean(psl))

    for sigma in jitter_grid:
        x_pos = x_nom[None, :] + rng.normal(0.0, float(sigma), size=(int(n_trials), int(n_drones)))
        low_sr, low_err, low_psl = eval_band(x_pos, low_freq_ghz, low_snr_db)
        high_sr, high_err, high_psl = eval_band(x_pos, high_freq_ghz, high_snr_db)
        dual_sr = 0.5 * (low_sr + high_sr)
        rows.append({
            "jitter_std_m": round(float(sigma), 4),
            "low_success_pct": round(low_sr, 1),
            "high_success_pct": round(high_sr, 1),
            "dual_proxy_pct": round(dual_sr, 1),
            "low_mean_err_deg": round(low_err, 2),
            "high_mean_err_deg": round(high_err, 2),
            "low_mean_psl_db": round(low_psl, 2),
            "high_mean_psl_db": round(high_psl, 2),
        })

    return pd.DataFrame(rows)
