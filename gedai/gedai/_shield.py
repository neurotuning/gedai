"""Spatial dipolarity-inflated threshold and subspace shield (matching MATLAB clean_EEG.m)."""

from __future__ import annotations

import re

import numpy as np
from scipy.linalg import eigh

from ..covariance.covariance import (
    _load_template_leadfield,
    _match_template_labels,
)
from ..sensai.sensai import _artifact_mask

_LABEL_ALIASES = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def _local_dipole_forward(r_elec: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Compute homogeneous infinite-medium 3-component dipole forward at electrodes."""
    diff_v = r_elec - pt[None, :]
    dist_v = np.maximum(np.linalg.norm(diff_v, axis=1, keepdims=True), 0.015)
    return diff_v / (dist_v**3)


def _resolve_elec_coords_als(info) -> np.ndarray | None:
    """Resolve 3D electrode coordinates in Brainstorm ALS meters matching MATLAB."""
    if info is None or "ch_names" not in info:
        return None
    ch_names = list(info["ch_names"])
    c = len(ch_names)
    if c == 0:
        return None

    cache = _load_template_leadfield()
    tmpl_names = cache["elec_names"]
    tmpl_locs = cache["elec_loc"]

    aliased = []
    for name in ch_names:
        s = str(name).strip()
        up = s.upper()
        if up in _LABEL_ALIASES:
            aliased.append(_LABEL_ALIASES[up])
        else:
            aliased.append(
                re.sub(
                    r"(?<![A-Za-z0-9])(T[3-6])(?![A-Za-z0-9])",
                    lambda m: _LABEL_ALIASES[m.group(1).upper()],
                    s,
                    flags=re.IGNORECASE,
                )
            )
    matched = _match_template_labels(aliased, tmpl_names)

    r_elec = np.zeros((c, 3), dtype=np.float64)
    chs = info.get("chs", [])
    for i in range(c):
        m_idx = matched[i]
        if m_idx >= 0:
            r_elec[i] = tmpl_locs[m_idx]
            continue
        if i < len(chs) and "loc" in chs[i]:
            loc = np.asarray(chs[i]["loc"][:3], dtype=np.float64)
            if np.all(np.isfinite(loc)) and not np.allclose(loc, 0.0):
                # Convert MNE head RAS (+X=Right, +Y=Anterior, +Z=Superior)
                # to Brainstorm ALS (+X=Anterior, +Y=Left, +Z=Superior)
                xyz = np.array([loc[1], -loc[0], loc[2]], dtype=np.float64)
                if np.max(np.abs(xyz)) > 1.0:
                    xyz = xyz / 1000.0
                r_elec[i] = xyz
                continue
        return None
    return r_elec


def build_dipole_shield(
    gain_full: np.ndarray | None,
    info,
    reference_cov: np.ndarray | None,
    signal_type: str = "eeg",
    reference_mode: str = "average",
    ref_spec: dict | None = None,
) -> dict | None:
    """Build amplitude-unlimited cortical vs. ocular dipole GOF shield (MATLAB DipoleGOF)."""
    if str(signal_type).lower() != "eeg":
        return None
    if gain_full is None or info is None or reference_cov is None:
        return None

    gain_arr = np.asarray(gain_full, dtype=np.float64)
    ref_arr = np.asarray(reference_cov, dtype=np.float64)
    if gain_arr.ndim != 2:
        return None
    c = gain_arr.shape[0]
    if (
        c < 8
        or c != len(info["ch_names"])
        or ref_arr.shape != (c, c)
        or gain_arr.shape[1] % 3 != 0
    ):
        return None

    h_mat = np.eye(c, dtype=np.float64) - np.ones((c, c), dtype=np.float64) / float(c)
    ref_low = str(reference_mode or "average").strip().lower()
    if ref_low in ("average", "avgref", "avg", "average-reference"):
        l_ref = h_mat @ gain_arr
    else:
        l_ref = gain_arr

    n_verts = gain_arr.shape[1] // 3
    lv_batch = l_ref.reshape(c, n_verts, 3).transpose(1, 0, 2)
    u_batch, s_batch, _ = np.linalg.svd(lv_batch, full_matrices=False)
    thr_c = 1e-10 * np.maximum(s_batch[:, 0:1], 1e-18)
    keep_c = s_batch > thr_c
    u_masked = np.where(keep_c[:, None, :], u_batch, 0.0)
    q_cortex_flat = np.ascontiguousarray(
        u_masked.transpose(1, 0, 2).reshape(c, 3 * n_verts), dtype=np.float64
    )

    r_elec = _resolve_elec_coords_als(info)
    if r_elec is None:
        return None

    eye_x = (0.088, 0.096)
    eye_z = (-0.004, 0.006)
    n_eye_bases = len(eye_x) * len(eye_z) * 3
    q_eye_flat = np.zeros((c, 3 * n_eye_bases), dtype=np.float64)
    b_ptr = 0
    has_channel_r = (
        ref_spec is not None
        and not ref_spec.get("is_external_ref", False)
        and bool(ref_spec.get("required_indices"))
        and "R" in ref_spec
    )
    for ex in eye_x:
        for ez in eye_z:
            p_l = np.array([ex, 0.032, ez], dtype=np.float64)
            p_r = np.array([ex, -0.032, ez], dtype=np.float64)
            g_l = _local_dipole_forward(r_elec, p_l)
            g_r = _local_dipole_forward(r_elec, p_r)
            g_bilat = np.column_stack(
                [g_l[:, 0] + g_r[:, 0], g_l[:, 2] + g_r[:, 2], g_l[:, 1] + g_r[:, 1]]
            )
            for gm in (g_l, g_r, g_bilat):
                if ref_low in ("average", "avgref", "avg", "average-reference"):
                    gm_ref = h_mat @ gm
                elif ref_low not in ("rest", "none", "raw"):
                    gm_ref = (ref_spec["R"] @ gm) if has_channel_r else (h_mat @ gm)
                else:
                    gm_ref = gm
                u_e, s_e, _ = np.linalg.svd(gm_ref, full_matrices=False)
                n_keep = min(3, int(np.sum(s_e > (1e-10 * max(float(s_e[0]), 1e-18)))))
                if n_keep > 0:
                    q_eye_flat[:, 3 * b_ptr : 3 * b_ptr + n_keep] = u_e[:, :n_keep]
                b_ptr += 1

    r_mat = 0.5 * (np.real(ref_arr) + np.real(ref_arr).T)
    tr_r = float(np.trace(r_mat))
    if np.isfinite(tr_r) and tr_r > 0.0:
        r_mat = r_mat / tr_r
    ds, vs = eigh(r_mat)
    ev_s = np.maximum(np.real(ds[::-1]), 0.0)
    v_s = np.real(vs[:, ::-1])
    cum_var = np.cumsum(ev_s) / max(float(np.sum(ev_s)), 1e-18)
    idx90 = np.flatnonzero(cum_var >= 0.90)
    idx95 = np.flatnonzero(cum_var >= 0.95)
    r90_raw = int(idx90[0]) + 1 if idx90.size > 0 else max(1, c - 2)
    r95_raw = int(idx95[0]) + 1 if idx95.size > 0 else max(1, c - 2)
    r90 = min(max(1, c - 2), r90_raw)
    r95 = min(max(1, c - 2), r95_raw)

    return {
        "Q_cortex_flat": q_cortex_flat,
        "Q_eye_flat": np.ascontiguousarray(q_eye_flat, dtype=np.float64),
        "V_r90": np.ascontiguousarray(v_s[:, :r90], dtype=np.float64),
        "V_r95": np.ascontiguousarray(v_s[:, :r95], dtype=np.float64),
        "r90": r90,
        "r95": r95,
    }


def shrink_epoch_covariance(cov_ep: np.ndarray, ref_cov: np.ndarray) -> np.ndarray:
    """Symmetrize and apply 1e-9 reference shrinkage before GEVD (GEDAI_per_band.m)."""
    c = 0.5 * (cov_ep + cov_ep.T)
    n_ch = c.shape[0]
    c_tr = float(np.trace(c)) / n_ch
    if c_tr > 0.0:
        c = (1.0 - 1e-9) * c + (1e-9 * c_tr) * ref_cov
    return 0.5 * (c + c.T)


def precompute_spatial_shield_bases(
    reference_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute top-K6 and top-K9 leadfield eigenvectors for spatial shielding."""
    ref = 0.5 * (
        np.asarray(reference_cov, dtype=np.float64)
        + np.asarray(reference_cov, dtype=np.float64).T
    )
    n_ch = ref.shape[0]
    tr = float(np.trace(ref))
    if np.isfinite(tr) and tr > 0.0:
        ref = ref / tr
    _, evecs = eigh(ref)
    v_lf = np.real(evecs[:, ::-1])
    k6 = min(8, min(max(3, int(np.floor(0.22 * n_ch + 0.5))), max(1, n_ch - 2)))
    k9 = min(11, min(max(5, int(np.floor(0.33 * n_ch + 0.5))), max(1, n_ch - 2)))
    return np.ascontiguousarray(v_lf[:, :k6]), np.ascontiguousarray(v_lf[:, :k9])


def _centered_movmean_1d(x: np.ndarray, win_len: int) -> np.ndarray:
    """Centered moving mean with edge shrinking matching MATLAB movmean(x, win_len)."""
    n_t = x.shape[-1]
    if win_len <= 1 or n_t <= 1:
        return x.copy()
    k = min(int(win_len), n_t)
    left = k // 2
    right = (k - 1) // 2
    idx = np.arange(n_t)
    lo = np.maximum(0, idx - left)
    hi = np.minimum(n_t, idx + right + 1)
    cs = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(x, dtype=np.float64)])
    return (cs[hi] - cs[lo]) / (hi - lo).astype(np.float64)


def reconstruct_epoch_artifact_with_shield(
    epoch_data: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    reference_cov: np.ndarray,
    threshold: float,
    v6: np.ndarray | None = None,
    v9: np.ndarray | None = None,
    enable_spatial_shield: bool = True,
    dipole_shield: dict | None = None,
) -> np.ndarray:
    """Reconstruct artifact signal for one epoch with optional spatial shield (clean_EEG.m)."""
    n_ch, epoch_samples = epoch_data.shape
    bad_mask = _artifact_mask(eigenvalues, threshold)
    if not np.any(bad_mask):
        return np.zeros((n_ch, epoch_samples), dtype=np.float64)

    bad_idx = np.flatnonzero(bad_mask)
    w_bad = np.asarray(eigenvectors[:, bad_idx], dtype=np.float64)
    tc_bad = np.array(w_bad.T @ epoch_data, dtype=np.float64, copy=True)
    p_bad = np.array(reference_cov @ w_bad, dtype=np.float64, copy=True)

    use_dipole_shield = (
        enable_spatial_shield
        and n_ch >= 8
        and isinstance(dipole_shield, dict)
        and "Q_cortex_flat" in dipole_shield
        and dipole_shield["Q_cortex_flat"].shape[0] == n_ch
    )

    if enable_spatial_shield and n_ch >= 8:
        if use_dipole_shield:
            v6 = dipole_shield["V_r90"]
            v9 = dipole_shield["V_r95"]
        elif v6 is None or v9 is None:
            v6, v9 = precompute_spatial_shield_bases(reference_cov)
        tiny = float(np.finfo(np.float64).tiny)
        win_len = max(5, int(np.floor(0.20 * epoch_samples + 0.5)))

        ev_i = np.abs(np.asarray(eigenvalues, dtype=np.float64))
        max_ev = float(np.max(ev_i))
        active_ev = ev_i[ev_i > max(1e-6 * max_ev, tiny)]
        if active_ev.size == 0:
            pos_ev = ev_i[ev_i > 0.0]
            ep_med_ev = float(np.median(pos_ev)) if pos_ev.size > 0 else 0.0
        else:
            ep_med_ev = float(np.median(active_ev))

        thr_f = float(threshold)
        thr_safe = max(thr_f, tiny)
        med_safe = max(ep_med_ev, tiny)

        for k, c_idx in enumerate(bad_idx):
            p_raw = p_bad[:, k].copy()
            p_unit = p_raw / max(float(np.linalg.norm(p_raw)), tiny)
            w_col = w_bad[:, k]
            w_unit = w_col / max(float(np.linalg.norm(w_col)), tiny)
            pw_cos = abs(float(p_unit @ w_unit))

            prot = 0.0
            if use_dipole_shield:
                proj_c = dipole_shield["Q_cortex_flat"].T @ p_unit
                gof_c = float(np.max(np.sum(proj_c.reshape(-1, 3) ** 2, axis=1)))
                proj_e = dipole_shield["Q_eye_flat"].T @ p_unit
                gof_e = float(np.max(np.sum(proj_e.reshape(-1, 3) ** 2, axis=1)))
                prot = (
                    min(1.0, max(0.0, (gof_c - 0.88) / 0.07))
                    * min(1.0, max(0.0, (gof_c - gof_e - 0.01) / 0.04))
                    * min(1.0, max(0.0, (0.60 - pw_cos) / 0.15))
                )
                if prot > 0.0:
                    tc_bad[k, :] = (1.0 - prot) * tc_bad[k, :]

            if prot < 1.0:
                ev_ep_r = float(ev_i[c_idx]) / med_safe
                g_ep = max(0.0, min(1.0, (32.0 - ev_ep_r) / 8.0))
                if g_ep <= 0.0:
                    continue

                sm6 = float(np.sum((v6.T @ p_unit) ** 2))
                sm9 = float(np.sum((v9.T @ p_unit) ** 2))
                ev_r = float(ev_i[c_idx]) / thr_safe

                s6 = max(0.0, (sm6 - 0.60) / 0.40)
                s9 = max(0.0, (sm9 - 0.70) / 0.30)
                g_pw = max(0.20, min(1.0, (0.60 - pw_cos) / 0.20))
                eff_r = 1.0 + 3.0 * (0.5 * s6 + 0.5 * s9) * g_pw * g_ep

                if ev_r < eff_r:
                    tc_bad[k, :] = 0.0
                else:
                    if sm9 > 0.70 and epoch_samples >= 16:
                        loc_p = _centered_movmean_1d(tc_bad[k, :] ** 2, win_len)
                        thr_p = (1.0 + (eff_r - 1.0) * g_ep) * thr_f
                        w_t = np.maximum(0.0, 1.0 - (thr_p / np.maximum(loc_p, tiny)) ** 2)
                        tc_bad[k, :] *= w_t
                    if ev_r < (1.0 + 2.0 * g_ep) and sm6 > 0.40:
                        s6_sub = min(1.0, max(0.0, (sm6 - 0.40) / 0.25))
                        keep_w = (
                            g_ep
                            * s6_sub
                            * max(0.0, 1.0 - ((ev_r - 1.0) / max(2.0 * g_ep, 1e-6)) ** 2)
                        )
                        p_bad[:, k] = p_raw - keep_w * (v6 @ (v6.T @ p_raw))

    return p_bad @ tc_bad
