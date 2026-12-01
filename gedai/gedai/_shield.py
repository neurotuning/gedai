"""Spatial dipolarity-inflated threshold and subspace shield (matching MATLAB clean_EEG.m)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from ..sensai.sensai import _artifact_mask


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

    if enable_spatial_shield and n_ch >= 8:
        if v6 is None or v9 is None:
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
