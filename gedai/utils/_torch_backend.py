"""PyTorch CPU backend acceleration for GEDAI linear algebra operations."""

from __future__ import annotations

import numpy as np

from ._checks import ensure_engine
from ._imports import import_optional_dependency


def has_torch() -> bool:
    """Check if PyTorch is installed and importable."""
    return import_optional_dependency("torch", raise_error=False) is not None


# Compatibility alias
resolve_engine = ensure_engine


def robust_cholesky_gevd(
    cov_a,
    cov_b,
    eps_jitter: float = 1e-6,
):
    """Batched Generalized Eigendecomposition with robust Cholesky factorization.

    Solves the generalized eigenvalue problem A V = B V Lambda for symmetric
    matrices cov_a and symmetric positive-definite (or regularized) reference cov_b.
    Satisfies V.mT @ B @ V = I and A @ V = B @ V @ diag(evals).

    Handles near-singular or non-strictly-positive-definite reference covariances
    via adaptive diagonal jitter fallback (cholesky_ex).

    Parameters
    ----------
    cov_a : torch.Tensor
        Symmetric matrix or batch of matrices with shape (..., n_channels, n_channels).
    cov_b : torch.Tensor
        Symmetric reference covariance matrix with shape (..., n_channels, n_channels)
        or (n_channels, n_channels).
    eps_jitter : float, default 1e-6
        Initial diagonal jitter scaling factor for fallback regularization.

    Returns
    -------
    evals : torch.Tensor
        Generalized eigenvalues in ascending order with shape (..., n_channels).
    evecs : torch.Tensor
        B-orthonormal eigenvectors with shape (..., n_channels, n_channels),
        where evecs[..., :, i] is the i-th eigenvector.
    """
    import torch

    # Enforce float64 for EEG/MEG linear algebra stability
    a = cov_a.to(torch.float64)
    b = cov_b.to(torch.float64)

    # Symmetrize inputs
    b = 0.5 * (b + b.mT)
    a = 0.5 * (a + a.mT)

    n_ch = b.shape[-1]

    # Robust Cholesky factorization with adaptive jitter fallback
    l_factor, info = torch.linalg.cholesky_ex(b)
    if bool((info != 0).any()):
        eye = torch.eye(n_ch, dtype=b.dtype, device=b.device)
        diag_mean = float(torch.diagonal(b, dim1=-2, dim2=-1).abs().mean())
        if diag_mean <= 0.0:
            diag_mean = 1e-12
        current_jitter = eps_jitter * diag_mean
        for _ in range(4):
            b_jittered = b + current_jitter * eye
            l_factor, info = torch.linalg.cholesky_ex(b_jittered)
            if not bool((info != 0).any()):
                break
            current_jitter *= 10.0
        if bool((info != 0).any()):
            raise RuntimeError(
                "Reference covariance matrix is not positive-definite even after "
                "adaptive jitter."
            )

    # Transform A to standard symmetric eigenproblem:
    # A_tilde = L^(-1) @ A @ L^(-T)
    c_mat = torch.linalg.solve_triangular(l_factor, a, upper=False)
    a_tilde = torch.linalg.solve_triangular(l_factor, c_mat.mT, upper=False).mT

    # Ensure exact numerical symmetry to prevent eigh drift
    a_tilde = 0.5 * (a_tilde + a_tilde.mT)

    # Standard symmetric eigendecomposition
    evals, y_mat = torch.linalg.eigh(a_tilde)

    # Back-transform eigenvectors: V = L^(-T) @ Y
    evecs = torch.linalg.solve_triangular(l_factor.mT, y_mat, upper=True)

    return evals, evecs


# Aliases for convenience and backward compatibility
batched_gevd_cholesky = robust_cholesky_gevd
gevd_torch = robust_cholesky_gevd


def precompute_gevd_torch(
    epochs_data: np.ndarray, reference_cov: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute GEVD across all epochs using PyTorch CPU.

    Parameters
    ----------
    epochs_data : np.ndarray, shape (n_epochs, n_channels, n_times)
    reference_cov : np.ndarray, shape (n_channels, n_channels)

    Returns
    -------
    all_eval : np.ndarray, shape (n_epochs, n_channels)
    all_evec : np.ndarray, shape (n_epochs, n_channels, n_channels)
    """
    import torch

    n_ep, n_ch, n_times = epochs_data.shape
    if n_times < 2:
        raise ValueError(
            "epochs_data must contain at least 2 time points per epoch to "
            "compute covariance."
        )

    x = torch.from_numpy(epochs_data).to(torch.float64)
    b = torch.from_numpy(reference_cov).to(torch.float64)
    b_sym = 0.5 * (b + b.mT)
    ref_scale = float(torch.trace(b_sym).item()) / float(n_ch)
    if np.isfinite(ref_scale) and ref_scale > 0.0:
        b_u = b_sym / ref_scale
        x_u = x / float(np.sqrt(ref_scale))
    else:
        ref_scale = 1.0
        b_u = b_sym
        x_u = x

    # Vectorized batch covariance + 1e-9 reference shrinkage (GEDAI_per_band.m)
    x_centered = x_u - x_u.mean(dim=-1, keepdim=True)
    covs = torch.bmm(x_centered, x_centered.mT) / (n_times - 1)
    covs = 0.5 * (covs + covs.mT)
    c_tr = torch.diagonal(covs, dim1=-2, dim2=-1).sum(dim=-1) / float(n_ch)
    shrink_mask = (c_tr > 0.0).view(-1, 1, 1)
    covs = torch.where(
        shrink_mask,
        (1.0 - 1e-9) * covs + (1e-9 * c_tr.view(-1, 1, 1)) * b_u,
        covs,
    )

    evals, evecs = robust_cholesky_gevd(covs, b_u)
    evecs = evecs / float(np.sqrt(ref_scale))

    return evals.cpu().numpy(), evecs.cpu().numpy()


def clean_epochs_batched_torch(
    epochs_data: np.ndarray,
    reference_cov: np.ndarray,
    threshold: float | np.ndarray | None = None,
    spatial_shield: bool = True,
    signal_type: str = "eeg",
    dipole_shield: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Process all epochs in a single batched tensor pass on PyTorch CPU.

    Parameters
    ----------
    epochs_data : np.ndarray, shape (n_epochs, n_channels, n_times)
        Multi-channel epoch data.
    reference_cov : np.ndarray, shape (n_channels, n_channels)
        Regularized reference covariance matrix.
    threshold : float | np.ndarray | None
        Eigenvalue threshold for artifact rejection (scalar or shape ``(n_epochs,)``).

    Returns
    -------
    cleaned_epochs : np.ndarray, shape (n_epochs, n_channels, n_times)
    artefact_epochs : np.ndarray, shape (n_epochs, n_channels, n_times)
    """
    import torch

    x = torch.from_numpy(epochs_data).to(torch.float64)
    b = torch.from_numpy(reference_cov).to(torch.float64)
    n_ch = x.shape[1]
    n_times = x.shape[-1]

    b_sym = 0.5 * (b + b.mT)
    ref_scale = float(torch.trace(b_sym).item()) / float(n_ch)
    if np.isfinite(ref_scale) and ref_scale > 0.0:
        amp_scale = float(np.sqrt(ref_scale))
        b_u = b_sym / ref_scale
        x_u = x / amp_scale
    else:
        amp_scale = 1.0
        b_u = b_sym
        x_u = x

    # Vectorized batch covariance + 1e-9 reference shrinkage (GEDAI_per_band.m)
    x_centered = x_u - x_u.mean(dim=-1, keepdim=True)
    covs = torch.bmm(x_centered, x_centered.mT) / max(1, n_times - 1)
    covs = 0.5 * (covs + covs.mT)
    c_tr = torch.diagonal(covs, dim1=-2, dim2=-1).sum(dim=-1) / float(n_ch)
    shrink_mask = (c_tr > 0.0).view(-1, 1, 1)
    covs = torch.where(
        shrink_mask,
        (1.0 - 1e-9) * covs + (1e-9 * c_tr.view(-1, 1, 1)) * b_u,
        covs,
    )

    # Batched GEVD
    if threshold is None:
        raise ValueError("threshold must be provided for deartifacting.")

    evals, evecs = robust_cholesky_gevd(covs, b_u)
    abs_evals = torch.abs(evals)
    thresh_arr = np.asarray(threshold, dtype=np.float64)
    if thresh_arr.ndim == 0:
        thresh_t = torch.tensor(float(thresh_arr), dtype=torch.float64, device=x.device)
    else:
        if thresh_arr.shape != (x.shape[0],):
            raise ValueError(
                f"Per-epoch threshold shape {thresh_arr.shape} must match n_epochs "
                f"({x.shape[0]})."
            )
        thresh_t = (
            torch.from_numpy(np.ascontiguousarray(thresh_arr))
            .to(dtype=torch.float64, device=x.device)
            .unsqueeze(1)
        )
    at_threshold = torch.abs(abs_evals - thresh_t) <= torch.abs(thresh_t) * 1e-12
    bad_mask = (abs_evals >= thresh_t) | at_threshold

    enable_shield = (
        bool(spatial_shield)
        and (str(signal_type).lower() in ("eeg", "meg"))
        and (n_ch >= 8)
    )
    if enable_shield:
        from ..gedai._shield import (
            precompute_spatial_shield_bases,
            reconstruct_epoch_artifact_with_shield,
        )

        ref_u_np = b_u.cpu().numpy()
        active_dipole_shield = (
            dipole_shield
            if isinstance(dipole_shield, dict)
            and "Q_cortex_flat" in dipole_shield
            and dipole_shield["Q_cortex_flat"].shape[0] == n_ch
            else None
        )
        if active_dipole_shield is not None:
            v6 = active_dipole_shield["V_r90"]
            v9 = active_dipole_shield["V_r95"]
        else:
            v6, v9 = precompute_spatial_shield_bases(ref_u_np)
        bad_ep_indices = torch.nonzero(bad_mask.any(dim=1), as_tuple=False).flatten().tolist()
        ep_u_np = x_u.cpu().numpy()
        artefact_u_np = np.zeros_like(ep_u_np, dtype=np.float64)
        if bad_ep_indices:
            ev_np = evals.cpu().numpy()
            evec_np = evecs.cpu().numpy()
            is_per_epoch = thresh_arr.ndim > 0
            for e in bad_ep_indices:
                thr_e = float(thresh_arr[e]) if is_per_epoch else float(thresh_arr)
                artefact_u_np[e] = reconstruct_epoch_artifact_with_shield(
                    ep_u_np[e],
                    ev_np[e],
                    evec_np[e],
                    ref_u_np,
                    thr_e,
                    v6=v6,
                    v9=v9,
                    enable_spatial_shield=True,
                    dipole_shield=active_dipole_shield,
                )
        artefact_np = artefact_u_np * amp_scale
        cleaned_np = np.asarray(epochs_data, dtype=np.float64) - artefact_np
        return cleaned_np, artefact_np

    signal_mask = ~bad_mask
    evecs_filtered = torch.where(
        signal_mask.unsqueeze(1), torch.zeros_like(evecs), evecs
    )

    # Direct Regularized Reference Covariance Projection:
    # artifact_tc = V_art.T @ X
    # artefact_data = C_ref @ V_art @ artifact_tc
    artifact_tc = torch.bmm(evecs_filtered.mT, x_u)
    rec = torch.bmm(evecs_filtered, artifact_tc)
    artefact_u = torch.matmul(b_u, rec)
    artefact_data = artefact_u * amp_scale
    cleaned_epochs = x - artefact_data

    return cleaned_epochs.cpu().numpy(), artefact_data.cpu().numpy()


def clean_continuous_stream_torch(
    stream: np.ndarray,
    reference_cov: np.ndarray,
    threshold: float | None = None,
    cosine_weights: np.ndarray | None = None,
    spatial_shield: bool = True,
    signal_type: str = "eeg",
    dipole_shield: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean segmented continuous stream in PyTorch with cosine windowing.

    Parameters
    ----------
    stream : np.ndarray, shape (n_epochs, n_channels, epoch_samples)
    reference_cov : np.ndarray, shape (n_channels, n_channels)
    threshold : float
    cosine_weights : np.ndarray | None, shape (epoch_samples,)

    Returns
    -------
    clean_out : np.ndarray, shape (n_channels, n_epochs * epoch_samples)
    noise_out : np.ndarray, shape (n_channels, n_epochs * epoch_samples)
    """
    import torch

    n_ep, n_ch, epoch_samples = stream.shape
    half = epoch_samples // 2

    clean, noise = clean_epochs_batched_torch(
        stream,
        reference_cov,
        threshold=threshold,
        spatial_shield=spatial_shield,
        signal_type=signal_type,
        dipole_shield=dipole_shield,
    )

    clean_t = torch.from_numpy(clean).to(torch.float64)
    noise_t = torch.from_numpy(noise).to(torch.float64)
    if cosine_weights is None:
        u = np.arange(1, epoch_samples + 1, dtype=np.float64)
        cosine_weights = 0.5 - 0.5 * np.cos(2 * u * np.pi / epoch_samples)
    cw = torch.from_numpy(cosine_weights).to(torch.float64)

    if n_ep == 1:
        pass
    else:
        # First epoch: fade in second half
        clean_t[0, :, half:] *= cw[half:]
        noise_t[0, :, half:] *= cw[half:]

        # Last epoch: fade out first half
        clean_t[-1, :, :half] *= cw[:half]
        noise_t[-1, :, :half] *= cw[:half]

        # Interior epochs: full cosine window
        if n_ep > 2:
            clean_t[1:-1] *= cw.view(1, 1, -1)
            noise_t[1:-1] *= cw.view(1, 1, -1)

    # Permute from (n_ep, n_ch, epoch_samples) to (n_ch, n_ep * epoch_samples)
    clean_out = clean_t.permute(1, 0, 2).reshape(n_ch, n_ep * epoch_samples)
    noise_out = noise_t.permute(1, 0, 2).reshape(n_ch, n_ep * epoch_samples)

    return clean_out.cpu().numpy(), noise_out.cpu().numpy()
