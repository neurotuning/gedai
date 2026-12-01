"""EWOK (EEG Wasserstein Optimal Kernel) covariance similarity and distance metric."""

from __future__ import annotations

import numpy as np


def _prep_cov(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetrize, trace-normalize, and compute PSD matrix square root."""
    c = np.asarray(cov, dtype=np.float64)
    c = 0.5 * (c + c.T)
    tr = float(np.trace(c))
    if np.isfinite(tr) and tr > 0.0:
        c = c / tr
    evals, evecs = np.linalg.eigh(c)
    evals = np.maximum(np.real(evals), 0.0)
    sqrt_c = (evecs * np.sqrt(evals)) @ evecs.T
    sqrt_c = 0.5 * (sqrt_c + sqrt_c.T)
    return c, sqrt_c


def _bures_pair(sqrt_c1: np.ndarray, c2_norm: np.ndarray) -> tuple[float, float]:
    """Compute EWOK (similarity, distance) from sqrt(C1) and normalized C2."""
    mid = sqrt_c1 @ c2_norm @ sqrt_c1
    mid = 0.5 * (mid + mid.T)
    evals = np.linalg.eigvalsh(mid)
    tr_s = float(np.sum(np.sqrt(np.maximum(np.real(evals), 0.0))))
    tr_s = float(np.clip(tr_s, 0.0, 1.0))
    dist = float(np.sqrt(max(0.0, 2.0 - 2.0 * tr_s)))
    sim = float(tr_s / (3.0 - 2.0 * tr_s))
    return sim, dist


def compute_ewok(
    cov1: np.ndarray,
    cov2: np.ndarray | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute trace-normalized Bures-Wasserstein Cauchy similarity (EWOK) and distance.

    Matches MATLAB ``EWOK.m``:
    ``similarity = tr_S / (3 - 2 * tr_S)`` in ``[0, 1]`` and
    ``d = sqrt(max(0, 2 - 2 * tr_S))`` in ``[0, sqrt(2)]``, where
    ``tr_S = Tr(sqrt(C1^(1/2) C2 C1^(1/2)))`` after unit-trace normalization.

    Parameters
    ----------
    cov1 : np.ndarray, shape (n_channels, n_channels) or (K1, n_channels, n_channels)
        SPD/PSD covariance matrix or batch of matrices.
    cov2 : np.ndarray | None, shape (n_channels, n_channels) or (K2, n_channels, n_channels)
        Second covariance matrix or batch. If ``None`` and ``cov1`` is 3D, computes
        the symmetric ``(K1, K1)`` pairwise similarity and distance matrices.

    Returns
    -------
    similarity : float or np.ndarray
    distance : float or np.ndarray
    """
    c1_arr = np.asarray(cov1, dtype=np.float64)
    if c1_arr.ndim == 2:
        if cov2 is None:
            return 1.0, 0.0
        _, s1 = _prep_cov(c1_arr)
        c2_arr = np.asarray(cov2, dtype=np.float64)
        if c2_arr.ndim == 2:
            c2_norm, _ = _prep_cov(c2_arr)
            return _bures_pair(s1, c2_norm)
        k2 = c2_arr.shape[0]
        sims = np.zeros((1, k2), dtype=np.float64)
        dists = np.zeros((1, k2), dtype=np.float64)
        for j in range(k2):
            c2_norm, _ = _prep_cov(c2_arr[j])
            sims[0, j], dists[0, j] = _bures_pair(s1, c2_norm)
        return sims, dists

    if c1_arr.ndim != 3:
        raise ValueError(f"cov1 must be 2D or 3D, got shape {c1_arr.shape}.")

    k1 = c1_arr.shape[0]
    c1_norms = []
    s1_list = []
    for i in range(k1):
        cn, sn = _prep_cov(c1_arr[i])
        c1_norms.append(cn)
        s1_list.append(sn)

    if cov2 is None:
        sims = np.eye(k1, dtype=np.float64)
        dists = np.zeros((k1, k1), dtype=np.float64)
        for i in range(k1):
            for j in range(i + 1, k1):
                s_val, d_val = _bures_pair(s1_list[i], c1_norms[j])
                sims[i, j] = sims[j, i] = s_val
                dists[i, j] = dists[j, i] = d_val
        return sims, dists

    c2_arr = np.asarray(cov2, dtype=np.float64)
    if c2_arr.ndim == 2:
        c2_arr = c2_arr[np.newaxis, :, :]
    k2 = c2_arr.shape[0]
    c2_norms = [_prep_cov(c2_arr[j])[0] for j in range(k2)]

    sims = np.zeros((k1, k2), dtype=np.float64)
    dists = np.zeros((k1, k2), dtype=np.float64)
    for i in range(k1):
        for j in range(k2):
            sims[i, j], dists[i, j] = _bures_pair(s1_list[i], c2_norms[j])

    if k1 == 1 and k2 == 1:
        return float(sims[0, 0]), float(dists[0, 0])
    return sims, dists

