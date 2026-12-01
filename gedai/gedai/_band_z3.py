"""Continuous band-local Z3 and subspace adaptation (matching MATLAB GEDAI.m)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit

from ..sensai.sensai import _precompute_gevd, compute_z3_noise_multiplier
from ..utils._checks import (
    _ensure_strength,
    strength_to_z3_scale,
    z3_scale_to_strength,
)
from ..wavelet.transform import _modwt_haar_single_band


def _matlab_round(val: float) -> int:
    return int(np.floor(val + 0.5))


def _clamp_strength(sc: float) -> float:
    return float(np.clip(z3_scale_to_strength(max(float(sc), 1e-12)), 0.0, 10.0))


def compute_band_z3_scales(
    raw_data: np.ndarray,
    sfreq: float,
    ref_cov: np.ndarray,
    strength: float | str,
    signal_type: str,
    actual_wavelet_level: int,
    wavelet_parameters: list[dict],
    wavelet_low_cutoff: float,
    engine: str = "auto",
) -> dict | None:
    """Compute continuous band-local Z3 strength scaling matching GEDAI_compute_band_z3_scales.

    Returns ``None`` if adaptation does not apply (e.g. 'auto+' / 'auto-' presets or <=2 ch).
    """
    sig_low = str(signal_type).lower()
    n_ch, _ = raw_data.shape
    if sig_low not in ("eeg", "meg") or n_ch <= 2:
        return None

    is_auto_mode = False
    resolved_strength = None
    if isinstance(strength, str):
        s_low = strength.strip().lower()
        if s_low in ("auto", "default", "standard"):
            is_auto_mode = True
        elif s_low in ("auto+", "aggressive", "more", "auto-", "conservative", "less"):
            return None
        else:
            resolved_strength = _ensure_strength(strength)
    else:
        resolved_strength = _ensure_strength(strength)

    # Ignore bands below wavelet_low_cutoff when >= 0.5 Hz (matching _fit_wavelet_band)
    active_params = [
        p
        for p in wavelet_parameters
        if not (wavelet_low_cutoff >= 0.5 and p["fmax"] <= wavelet_low_cutoff)
    ]
    num_proc = len(active_params)
    if num_proc < 1:
        return None

    raw_d = np.asarray(raw_data, dtype=np.float64)
    raw_scale = float(np.sqrt(np.sum(np.var(raw_d, axis=1, ddof=1))))
    if not np.isfinite(raw_scale) or raw_scale <= 0.0:
        return None
    raw_norm = raw_d / raw_scale

    ref_d = np.asarray(np.real(ref_cov), dtype=np.float64)
    ref_d = 0.5 * (ref_d + ref_d.T)
    ref_tr = float(np.trace(ref_d))
    if np.isfinite(ref_tr) and ref_tr > 0.0:
        ref_d = ref_d / ref_tr

    reg_val = float(np.trace(ref_d)) / n_ch
    ref_reg = 0.95 * ref_d + 0.05 * reg_val * np.eye(n_ch, dtype=np.float64)
    ref_reg = 0.5 * (ref_reg + ref_reg.T)

    tiny = float(np.finfo(np.float64).tiny)
    m_d = float(min(3, n_ch))
    m_int = int(round(m_d))
    m_min = m_d / max(m_d - 1.0, 1.0)
    c1_fl = (m_d - 1.0) / m_d

    _, vs_asc = eigh(ref_reg)
    vs = vs_asc[:, ::-1]
    evecs_t = np.ascontiguousarray(vs[:, :m_int])
    evecs_lead = np.ascontiguousarray(vs[:, : min(m_int**2, max(1, n_ch - 1))])

    c_glob = np.cov(raw_norm)
    c_glob = 0.5 * (c_glob + c_glob.T)
    dg_asc, vg_asc = np.linalg.eigh(c_glob)
    ord_g = np.argsort(np.abs(dg_asc))[::-1]
    ev_g = np.abs(dg_asc[ord_g])
    vg = vg_asc[:, ord_g]

    # Match MATLAB 1-based index slices carefully
    mid_lo = max(1, _matlab_round(0.20 * n_ch) - 1)
    mid_hi = max(mid_lo + 1, max(3, _matlab_round(0.35 * n_ch)))
    tail80_lo = max(1, _matlab_round(0.80 * n_ch) - 1)
    tail85_lo = max(1, _matlab_round(0.85 * n_ch) - 1)
    tail_hi = max(tail80_lo + 1, max(2, n_ch - 1))

    med_head = float(np.median(ev_g[:m_int]))
    med_mid = float(np.median(ev_g[mid_lo:mid_hi]))
    med_tail80 = float(np.median(ev_g[tail80_lo:tail_hi]))
    med_tail85 = float(
        np.median(ev_g[min(tail85_lo, tail_hi - 1) : tail_hi])
    )
    med_top2 = float(np.median(ev_g[: min(2, n_ch)]))

    log_tail = float(np.log10(max(med_tail80 / max(med_head, tiny), tiny)))
    log_mid_tail = float(np.log10(max(med_tail85 / max(med_mid, tiny), tiny)))
    head_mid = float(np.log10(max(med_top2 / max(med_mid, tiny), tiny)))

    dip_frac = float(np.trace(evecs_lead.T @ c_glob @ evecs_lead) / max(float(np.trace(c_glob)), tiny))
    vmid_lo = min(n_ch, 3) - 1
    vmid_hi = max(min(n_ch, 3), min(n_ch - 1, _matlab_round(0.40 * n_ch)))
    if vmid_hi <= vmid_lo:
        vmid_hi = min(n_ch, vmid_lo + 1)
    v_mid = vg[:, vmid_lo:vmid_hi]
    c_mid = (v_mid * ev_g[vmid_lo:vmid_hi]) @ v_mid.T
    dip_mid = float(np.trace(evecs_lead.T @ c_mid @ evecs_lead) / max(float(np.trace(c_mid)), tiny))
    dip_eff = 0.5 * (dip_frac + dip_mid)

    raw_norm_t = raw_norm.T
    m_eff_vec = np.full(num_proc, m_d, dtype=np.float64)
    pr_vec = np.full(num_proc, m_d, dtype=np.float64)
    c1_vec = np.full(num_proc, c1_fl, dtype=np.float64)
    burst_vec = np.ones(num_proc, dtype=np.float64)
    f_c_vec = np.zeros(num_proc, dtype=np.float64)
    band_cache: dict[int, np.ndarray] = {}

    for idx_b, p in enumerate(active_params):
        w = int(p["band_index"])
        fmin_eff = float(p["fmin"]) if float(p["fmin"]) > 0.0 else float(p["fmax"]) * 0.5
        f_c_vec[idx_b] = float(np.sqrt(fmin_eff * float(p["fmax"])))

        wb_raw = _modwt_haar_single_band(
            raw_norm_t, actual_wavelet_level, w, engine=engine
        )
        # Rescale back to original amplitude units for reuse in AdaptiveMultibandGedai
        band_cache[w] = wb_raw * raw_scale

        ep_s = int(p["n_samples"])
        if ep_s % 2 != 0:
            ep_s += 1
        n_ep = wb_raw.shape[1] // ep_s
        if n_ep < 1:
            continue
        wb_ep = (
            wb_raw[:, : n_ep * ep_s]
            .reshape(n_ch, n_ep, ep_s)
            .transpose(1, 0, 2)
        )
        all_eval, all_evec = _precompute_gevd(wb_ep, ref_reg, engine=engine)
        m_f, c1_f, pr_f, b_f = compute_z3_noise_multiplier(
            all_eval,
            all_evec,
            ref_reg,
            evecs_t,
            m_int,
            min_threshold=0.0,
            epoch_samples=ep_s,
        )
        m_eff_vec[idx_b] = m_f
        c1_vec[idx_b] = c1_f
        pr_vec[idx_b] = pr_f
        burst_vec[idx_b] = b_f

    w_eeg_vec = np.exp(-0.5 * (np.log2(f_c_vec / 10.0) / 1.50) ** 2)
    w_slow_vec = np.exp(-0.5 * (np.log2(f_c_vec / 6.0) / 1.00) ** 2)
    pr_slow = float(np.sum(w_slow_vec * pr_vec) / max(float(np.sum(w_slow_vec)), 1e-12))
    m_eff_eeg = float(np.sum(w_eeg_vec * m_eff_vec) / max(float(np.sum(w_eeg_vec)), 1e-12))
    pk_burst = float(np.sum(w_eeg_vec * burst_vec) / max(float(np.sum(w_eeg_vec)), 1e-12))
    log_burst = float(np.log10(max(pk_burst, 1.0)))

    w_dip_mid = float(expit((max(dip_mid, dip_eff) - 0.72) / 0.020))
    w_head = float(expit((head_mid - 2.15) / 0.10))
    w_pr_slow = float(expit(-(pr_slow - 2.25) / 0.18))
    w_burst = float(expit((log_burst - 1.25) / 0.15))
    w_macro = (1.0 - w_dip_mid) * w_head * w_pr_slow * w_burst

    r_sub_g = (m_d**3) / max(float(n_ch - 1), 1.0)
    w_ch_dof_g = float(expit((r_sub_g - 0.85) / 0.08))
    w_hi_meff = (1.0 - w_ch_dof_g) * max(
        0.0, min(1.0, (m_eff_eeg - (m_d - 1.0)) / max(0.4 * m_d, 1e-12))
    )

    w_tail = float(expit(-(log_tail + 3.85) / 0.10))
    w_mid_tail = float(expit(-(log_mid_tail + 1.85) / 0.08))
    w_dip = float(expit((dip_eff - 0.55) / 0.020))
    w_rank = w_tail * w_mid_tail * w_dip * (1.0 - w_macro)

    if is_auto_mode:
        sc_opt = 0.50 * (2.0 ** (w_rank - w_macro))
    else:
        sc_opt = strength_to_z3_scale(float(resolved_strength))

    s_hi = float(expit((sc_opt - 0.35) / 0.025))
    sc_lo_c = max(0.22, (2.0 * sc_opt) ** 1.5)
    sc_hi_c = max(sc_opt, 1.0)
    sc_clean = (sc_lo_c ** (1.0 - s_hi)) * (sc_hi_c**s_hi)
    sc_alpha_ceil = max(sc_opt, 1.0)
    p_dirty = max(0.0, min(1.0, (1.0 - sc_opt) / 0.50))

    w_eeg_band = np.exp(-0.5 * (np.log2(f_c_vec / 12.0) / 1.60) ** 2)
    w_clean_vec = np.minimum(1.0, np.maximum(0.0, (m_eff_vec - m_min) / max(m_d - m_min, 1e-12)))
    w_mean_eeg = float(np.sum(w_eeg_band * w_clean_vec) / max(float(np.sum(w_eeg_band)), 1e-12))
    sel = w_eeg_band > 0.15
    w_max_eeg = float(np.max(w_clean_vec * sel)) if np.any(sel) else 0.0
    w_bb_clean = s_hi * w_max_eeg + (1.0 - s_hi) * w_mean_eeg
    sc_bb_base = sc_opt * ((sc_clean / max(sc_opt, 1e-12)) ** w_bb_clean)

    bb_nm_override = None
    if is_auto_mode:
        w_alpha_gate = w_macro
        w_dip_3s = 0.0
    else:
        w_bal = (1.0 - w_rank) * max(0.0, 1.0 - ((sc_opt - 0.65) / 0.10) ** 2)
        w_alpha_gate = max(w_macro, (1.0 - s_hi) * (1.0 - w_rank))
        w_dip_3s = w_bal * w_hi_meff
        if w_dip_3s > 1e-6:
            nm_bb_0 = sc_bb_base * max(m_eff_eeg, m_min)
            bb_nm_override = float((nm_bb_0 ** (1.0 - w_dip_3s)) * (m_d**w_dip_3s))

    bb_strength = _clamp_strength(sc_bb_base)

    band_strengths: dict[int, float] = {}
    band_nm_overrides: dict[int, float | None] = {}
    for idx_b, p in enumerate(active_params):
        w = int(p["band_index"])
        w_c = float(w_clean_vec[idx_b])
        sc_dirty = sc_opt * (min(1.0, float(m_eff_vec[idx_b]) / m_d) ** (0.5 * p_dirty))
        w_alpha = w_alpha_gate * float(np.exp(-0.5 * (np.log2(f_c_vec[idx_b] / 9.0) / 0.45) ** 2))
        sc_clean_f = (sc_clean ** (1.0 - w_alpha)) * (sc_alpha_ceil**w_alpha)
        sc_band_0 = (sc_dirty ** (1.0 - w_c)) * (sc_clean_f**w_c)

        band_strengths[w] = _clamp_strength(sc_band_0)
        if w_dip_3s > 1e-6:
            nm_f_0 = sc_band_0 * max(float(m_eff_vec[idx_b]), m_min)
            band_nm_overrides[w] = float((nm_f_0 ** (1.0 - w_dip_3s)) * (m_d**w_dip_3s))
        else:
            band_nm_overrides[w] = None

    return {
        "bb_strength": bb_strength,
        "bb_nm_override": bb_nm_override,
        "band_strengths": band_strengths,
        "band_nm_overrides": band_nm_overrides,
        "band_cache": band_cache,
        "w_rank": w_rank,
        "w_macro": w_macro,
        "m_eff_eeg": m_eff_eeg,
        "dip_frac": dip_frac,
        "sc_opt": sc_opt,
        "sc_bb_base": sc_bb_base,
    }

