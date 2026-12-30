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

    wavelength = C0 / (float(freq_ghz) * 1e9)
    theta_t = np.deg2rad(float(target_angle_deg))

    # Approximate 1D projection of node range offsets relative to array centroid
    centroid = float(np.mean(pos))
    range_offsets = (pos - centroid) * np.sin(theta_t)
    rx_ranges = np.maximum(float(target_range_m) + range_offsets, 10.0)

    # Radial velocity component + small per-node clock/platform jitter
    v_rad = float(target_velocity_mps) * np.cos(theta_t)
    doppler_hz = 2.0 * v_rad / wavelength
    doppler_spread_hz = float(np.std(rng.normal(0.0, 0.8, size=n_nodes)))

    # Simplified distributed radar SNR proxy (normalized gain ~ N_coh for coherent sum)
    boltzmann = 1.38e-23
    noise_power_w = boltzmann * float(noise_temp_k) * (float(bandwidth_mhz) * 1e6)
    gain_proxy = 1.0  # unit element gain proxy
    tx_term = (float(tx_power_w) * gain_proxy * float(rcs_m2) * (wavelength ** 2)) / (
        (4.0 * np.pi) ** 3 * (float(target_range_m) ** 4)
    )
    # Coherent phase error degrades effective combining gain
    phase_err = rng.normal(0.0, 0.15, size=n_nodes)
    coherent_factor = np.abs(np.mean(np.exp(1j * phase_err))) ** 2 * n_nodes

    snr_linear = max((tx_term * coherent_factor) / max(noise_power_w, 1e-30), 1e-12)
    snr_db = float(10.0 * np.log10(snr_linear))

    # Velocity resolution proxy: delta_v = lambda / (2 * T_dwell)
    vel_res_mps = float(wavelength / max(2.0 * float(dwell_time_s), 1e-6))

    # Synthetic fast-time/slow-time Doppler spectrum around target Doppler
    vel_axis = np.linspace(-60.0, 60.0, 241)
    freq_axis = 2.0 * vel_axis / wavelength
    rx_phases = np.exp(-1j * 4.0 * np.pi * rx_ranges / wavelength + 1j * phase_err)
    beam_coh = float(np.abs(np.mean(rx_phases)))
    spectrum = np.exp(-0.5 * ((freq_axis - doppler_hz) / max(doppler_hz * 0.08 + 5.0, 1.0)) ** 2)
    spectrum = beam_coh * spectrum + rng.normal(0.0, 0.03, size=freq_axis.size)
    spectrum_db = 20.0 * np.log10(np.maximum(spectrum / max(float(np.max(spectrum)), 1e-12), 1e-4))

    return {
        "wavelength_m": float(wavelength),
        "doppler_hz": float(doppler_hz),
        "doppler_spread_hz": float(doppler_spread_hz),
        "velocity_resolution_mps": vel_res_mps,
        "distributed_snr_db": snr_db,
        "coherent_combining_gain_linear": float(coherent_factor),
        "vel_axis_mps": vel_axis,
        "spectrum_db": spectrum_db,
    }
