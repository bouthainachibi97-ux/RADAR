from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from swarm_radar_model import (
    C0,
    optimize_swarm_positions_scipy,
    run_monte_carlo_jitter,
    simulate_distributed_radar_doppler,
    simulate_dual_band_swarm,
)

st.set_page_config(page_title="LTH PA2026/3532 Dual-Band Swarm Radar + MC", layout="wide")


@st.cache_data(show_spinner=False)
def cached_monte_carlo(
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
):
    return run_monte_carlo_jitter(
        n_drones=n_drones,
        base_spacing_m=base_spacing_m,
        max_jitter_m=max_jitter_m,
        n_jitter_steps=n_jitter_steps,
        n_trials=n_trials,
        steer_deg=steer_deg,
        low_freq_ghz=low_freq_ghz,
        high_freq_ghz=high_freq_ghz,
        low_snr_db=low_snr_db,
        high_snr_db=high_snr_db,
        max_pointing_err_deg=max_pointing_err_deg,
        max_psl_db=max_psl_db,
        seed=seed,
    )


def compute_pattern_only_db(
    positions_m: np.ndarray, freq_ghz: float, steer_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    angles_deg = np.linspace(-90.0, 90.0, 721)
    theta = np.deg2rad(angles_deg)
    theta0 = np.deg2rad(float(steer_deg))
    wavelength = C0 / (max(float(freq_ghz), 1e-6) * 1e9)
    k = 2.0 * np.pi / wavelength
    weights = np.exp(1j * k * positions_m * np.sin(theta0))
    steering = np.exp(-1j * k * np.outer(np.sin(theta), positions_m))
    af = np.abs(steering @ weights)
    af_db = 20.0 * np.log10(np.maximum(af / max(float(np.max(af)), 1e-12), 1e-6))
    return angles_deg, af_db


def format_hpbw(val: float) -> str:
    return "N/A" if not np.isfinite(val) else f"{val:.1f}"


st.title("Dual-Band Distributed Drone-Swarm Radar Explorer (LTH PA2026/3532)")
st.caption(
    "Analytical Array Factor pre-screening, Monte Carlo jitter sweep, SciPy position optimization, "
    "and a simplified distributed radar + Doppler proxy (no full MoM/FEM solver or chamber measurements)."
)

with st.sidebar:
    st.subheader("Swarm Geometry")
    n_drones = st.slider("Drone Nodes (N)", 4, 24, 8, 1)
    base_spacing_m = st.slider("Nominal Spacing (m)", 0.03, 0.50, 0.12, 0.01)
    jitter_std_m = st.slider("Snapshot Jitter STD (m)", 0.0, 0.15, 0.02, 0.005)
    steer_deg = st.slider("Steering Angle (deg)", -60.0, 60.0, 15.0, 1.0)

    st.subheader("Dual-Band RF Parameters")
    low_freq_ghz = st.slider("Low Band Freq (GHz)", 0.5, 4.0, 1.5, 0.1)
    low_snr_db = st.slider("Low Band SNR (dB)", 0.0, 30.0, 18.0, 1.0)
    high_freq_ghz = st.slider("High Band Freq (GHz)", 5.0, 24.0, 10.0, 0.5)
    high_snr_db = st.slider("High Band SNR (dB)", 0.0, 30.0, 12.0, 1.0)

    st.subheader("Monte Carlo Sweep")
    max_jitter_m = st.slider("Max Jitter Sweep (m)", 0.02, 0.25, 0.12, 0.01)
    n_jitter_steps = st.slider("Jitter Steps", 5, 25, 13, 1)
    n_trials = st.slider("Trials per Jitter Step", 30, 300, 100, 10)
    max_pointing_err_deg = st.slider("Max Pointing Error (deg)", 2.0, 25.0, 8.0, 1.0)
    max_psl_db = st.slider("Max PSL Threshold (dB)", -20.0, 0.0, -10.0, 1.0)

    st.subheader("SciPy Optimization")
    max_shift_m = st.slider("Max Shift from Nominal (m)", 0.005, 0.10, 0.03, 0.005)
    mainlobe_guard_deg = st.slider("Mainlobe Guard (+/- deg)", 10.0, 45.0, 25.0, 1.0)
    maxiter = st.slider("Optimizer Max Iterations", 20, 250, 100, 10)

    st.subheader("Distributed Radar & Doppler")
    target_range_m = st.slider("Target Range (m)", 200.0, 5000.0, 1500.0, 100.0)
    target_velocity_mps = st.slider("Target Speed (m/s)", 0.0, 60.0, 18.0, 1.0)
    dwell_time_s = st.slider("Coherent Dwell Time (s)", 0.005, 0.20, 0.05, 0.005)

    seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

x_nom, x_act, low, high, _, _ = simulate_dual_band_swarm(
    n_drones=n_drones,
    base_spacing_m=base_spacing_m,
    jitter_std_m=jitter_std_m,
    steer_deg=steer_deg,
    low_freq_ghz=low_freq_ghz,
    high_freq_ghz=high_freq_ghz,
    low_snr_db=low_snr_db,
    high_snr_db=high_snr_db,
    seed=int(seed),
)

d_over_lam_low = base_spacing_m / max(low["wavelength_m"], 1e-9)
d_over_lam_high = base_spacing_m / max(high["wavelength_m"], 1e-9)

mc_df = cached_monte_carlo(
    n_drones=n_drones,
    base_spacing_m=base_spacing_m,
    max_jitter_m=max_jitter_m,
    n_jitter_steps=n_jitter_steps,
    n_trials=n_trials,
    steer_deg=steer_deg,
    low_freq_ghz=low_freq_ghz,
    high_freq_ghz=high_freq_ghz,
    low_snr_db=low_snr_db,
    high_snr_db=high_snr_db,
    max_pointing_err_deg=max_pointing_err_deg,
    max_psl_db=max_psl_db,
    seed=int(seed),
)

mid_row = mc_df.iloc[len(mc_df) // 2]
end_row = mc_df.iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Low-Band HPBW (deg)",
    format_hpbw(low["hpbw_deg"]),
    delta=f"PSL {low['psl_db']:.1f} dB | d/lam {d_over_lam_low:.2f}",
)
c2.metric(
    "High-Band HPBW (deg)",
    format_hpbw(high["hpbw_deg"]),
    delta=f"PSL {high['psl_db']:.1f} dB | d/lam {d_over_lam_high:.2f}",
)
c3.metric(
    "Mid-Jitter Dual Proxy",
    f"{mid_row['dual_proxy_pct']:.0f}%",
    delta=f"L {mid_row['low_success_pct']:.0f}% / H {mid_row['high_success_pct']:.0f}%",
)
c4.metric(
    "Max-Jitter Dual Proxy",
    f"{end_row['dual_proxy_pct']:.0f}%",
    delta=f"L {end_row['low_success_pct']:.0f}% / H {end_row['high_success_pct']:.0f}%",
)

if d_over_lam_high > 0.5:
    st.warning(
        f"High-band spacing ratio d/lambda = {d_over_lam_high:.2f} (> 0.5): grating lobes and strong "
        "jitter-induced sidelobes are expected. Use the SciPy optimizer below or reduce spacing."
    )

fig, (ax1, ax2, ax3) = plt.subplots(
    3,
    1,
    figsize=(10.5, 9.6),
    constrained_layout=True,
    gridspec_kw={"height_ratios": [1.5, 1.5, 1.9]},
)

ax1.plot(low["angles_deg"], low["af_nom_db"], color="#94a3b8", ls="--", lw=1.0, label="Low ULA (Nominal)")
ax1.plot(low["angles_deg"], low["af_act_db"], color="#0f766e", lw=1.8, label=f"Low Swarm ({low_freq_ghz:.1f} GHz)")
ax1.axvline(steer_deg, color="#dc2626", ls=":", lw=1.1)
ax1.set_ylim(-45, 2)
ax1.set_xlim(-90, 90)
ax1.set_ylabel("AF (dB)")
ax1.set_title(f"Snapshot Low-Band Pattern (d/lambda = {d_over_lam_low:.2f})")
ax1.grid(True, alpha=0.25)
ax1.legend(frameon=False, loc="lower right")

ax2.plot(high["angles_deg"], high["af_nom_db"], color="#94a3b8", ls="--", lw=1.0, label="High ULA (Nominal)")
ax2.plot(high["angles_deg"], high["af_act_db"], color="#1d4ed8", lw=1.8, label=f"High Swarm ({high_freq_ghz:.1f} GHz)")
ax2.axvline(steer_deg, color="#dc2626", ls=":", lw=1.1)
ax2.set_ylim(-45, 2)
ax2.set_xlim(-90, 90)
ax2.set_xlabel("Angle (deg)")
ax2.set_ylabel("AF (dB)")
ax2.set_title(f"Snapshot High-Band Pattern (d/lambda = {d_over_lam_high:.2f})")
ax2.grid(True, alpha=0.25)
ax2.legend(frameon=False, loc="lower right")

ax3.plot(mc_df["jitter_std_m"], mc_df["low_success_pct"], marker="o", color="#0f766e", lw=2.0, label="Low-Band Success (%)")
ax3.plot(mc_df["jitter_std_m"], mc_df["high_success_pct"], marker="s", color="#1d4ed8", lw=2.0, label="High-Band Success (%)")
ax3.plot(
    mc_df["jitter_std_m"],
    mc_df["dual_proxy_pct"],
    marker="^",
    color="#d97706",
    ls="--",
    lw=2.0,
    label="Dual-Band Heuristic Proxy (%)",
)
ax3.set_ylim(-3, 105)
ax3.set_xlabel("Position Jitter STD (m)")
ax3.set_ylabel("Success Rate (%)")
ax3.set_title(
    f"Monte Carlo Success Rate ({n_trials} trials/step | err <= {max_pointing_err_deg:.0f} deg, PSL <= {max_psl_db:.0f} dB)"
)
ax3.grid(True, alpha=0.25)
ax3.legend(frameon=False, loc="lower left")

st.pyplot(fig)

out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)
png_path = out_dir / "dual_band_mc_diagnostics.png"
fig.savefig(png_path, dpi=180)
plt.close(fig)

st.download_button(
    "Download Monte Carlo CSV",
    data=mc_df.to_csv(index=False).encode("utf-8"),
    file_name="monte_carlo_dual_band_swarm.csv",
    mime="text/csv",
)
st.download_button(
    "Download Diagnostic PNG",
    data=png_path.read_bytes(),
    file_name="dual_band_mc_diagnostics.png",
    mime="image/png",
)

st.divider()
st.subheader("Distributed Radar + Doppler Proxy (High-Band)")
dop = simulate_distributed_radar_doppler(
    positions_m=x_act,
    freq_ghz=high_freq_ghz,
    target_range_m=target_range_m,
    target_angle_deg=steer_deg,
    target_velocity_mps=target_velocity_mps,
    dwell_time_s=dwell_time_s,
    seed=int(seed),
)

d1, d2, d3, d4 = st.columns(4)
d1.metric("Doppler Shift", f"{dop['doppler_hz']:.1f} Hz")
d2.metric("Velocity Resolution", f"{dop['velocity_resolution_mps']:.2f} m/s")
d3.metric("Distributed SNR Proxy", f"{dop['distributed_snr_db']:.1f} dB")
d4.metric("Coherent Gain Proxy", f"{dop['coherent_combining_gain_linear']:.2f}x")

fig_dop, ax_dop = plt.subplots(figsize=(10.5, 3.4), constrained_layout=True)
ax_dop.plot(dop["vel_axis_mps"], dop["spectrum_db"], color="#0f766e", lw=1.8)
ax_dop.axvline(target_velocity_mps, color="#dc2626", ls="--", lw=1.2, label=f"Target {target_velocity_mps:.0f} m/s")
ax_dop.set_xlabel("Radial Velocity (m/s)")
ax_dop.set_ylabel("Normalized Power (dB)")
ax_dop.set_title("Simplified Distributed Radar Doppler Response (Proxy)")
ax_dop.grid(True, alpha=0.25)
ax_dop.legend(frameon=False, loc="upper right")
st.pyplot(fig_dop)
plt.close(fig_dop)

st.divider()
st.subheader("SciPy Node Position Optimization (High-Band PSL Reduction)")
opt_key = (
    n_drones,
    base_spacing_m,
    jitter_std_m,
    steer_deg,
    high_freq_ghz,
    max_shift_m,
    mainlobe_guard_deg,
    maxiter,
    int(seed),
)
run_opt = st.button("Optimize Swarm Positions", type="primary")

if run_opt:
    with st.spinner("Running SciPy position optimization..."):
        st.session_state["opt_result"] = optimize_swarm_positions_scipy(
            nominal_m=x_nom,
            jittered_m=x_act,
            high_freq_ghz=high_freq_ghz,
            steer_deg=steer_deg,
            max_shift_m=max_shift_m,
            mainlobe_guard_deg=mainlobe_guard_deg,
            maxiter=maxiter,
        )
        st.session_state["opt_key"] = opt_key

if "opt_result" in st.session_state and st.session_state.get("opt_key") == opt_key:
    opt = st.session_state["opt_result"]
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("High-Band PSL Before", f"{opt['psl_before_db']:.2f} dB")
    o2.metric(
        "High-Band PSL After",
        f"{opt['psl_after_db']:.2f} dB",
        delta=f"{-opt['psl_improvement_db']:.2f} dB",
    )
    o3.metric("Max Shift from Nominal", f"{opt['max_abs_shift_from_nominal_m']*100:.2f} cm")
    o4.metric("Solver Status", "Converged" if opt["success"] else "Check")

    angles_opt, af_before_db = compute_pattern_only_db(x_act, high_freq_ghz, steer_deg)
    _, af_after_db = compute_pattern_only_db(opt["optimized_m"], high_freq_ghz, steer_deg)

    fig_opt, (ax_pat, ax_shift) = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.4),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )

    ax_pat.plot(angles_opt, af_before_db, color="#dc2626", ls="--", lw=1.6, label="Before Optimization (Jittered)")
    ax_pat.plot(angles_opt, af_after_db, color="#0f766e", lw=2.0, label="After SciPy Optimization")
    ax_pat.axvline(steer_deg, color="#334155", ls=":", lw=1.1)
    ax_pat.set_ylim(-45, 2)
    ax_pat.set_xlim(-90, 90)
    ax_pat.set_xlabel("Angle (deg)")
    ax_pat.set_ylabel("High-Band AF (dB)")
    ax_pat.set_title(f"High-Band Pattern Comparison ({high_freq_ghz:.1f} GHz)")
    ax_pat.grid(True, alpha=0.25)
    ax_pat.legend(frameon=False, loc="lower right")

    node_idx = np.arange(1, len(x_nom) + 1)
    delta_cm = opt["delta_m"] * 100.0
    ax_shift.bar(node_idx, delta_cm, color="#1d4ed8", alpha=0.85)
    ax_shift.axhline(0.0, color="#64748b", lw=1.0)
    ax_shift.set_xlabel("Drone Node Index")
    ax_shift.set_ylabel("Correction Shift delta_m (cm)")
    ax_shift.set_title(f"Per-Node Shifts ({opt['solver']})")
    ax_shift.grid(True, axis="y", alpha=0.25)

    st.pyplot(fig_opt)
    plt.close(fig_opt)

    pos_df = pd.DataFrame({
        "node": node_idx,
        "nominal_m": np.round(x_nom, 4),
        "jittered_m": np.round(x_act, 4),
        "optimized_m": np.round(opt["optimized_m"], 4),
        "correction_delta_m": np.round(opt["delta_m"], 4),
    })
    st.dataframe(pos_df, use_container_width=True)
    st.download_button(
        "Download Optimized Positions CSV",
        data=pos_df.to_csv(index=False).encode("utf-8"),
        file_name="optimized_swarm_positions.csv",
        mime="text/csv",
    )
elif "opt_result" in st.session_state:
    st.info("Swarm or optimization settings changed. Click **Optimize Swarm Positions** to recompute.")
