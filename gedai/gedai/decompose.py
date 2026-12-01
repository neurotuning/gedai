import numpy as np

from ..sensai.sensai import _scale_invariant_eigh
from ..utils._checks import ensure_engine
from ..utils._torch_backend import (
    batched_gevd_cholesky,
    clean_epochs_batched_torch,
    robust_cholesky_gevd,
)
from ._shield import (
    precompute_spatial_shield_bases,
    reconstruct_epoch_artifact_with_shield,
    shrink_epoch_covariance,
)

__all__ = [
    "_clean_epochs",
    "robust_cholesky_gevd",
    "batched_gevd_cholesky",
]


def _clean_epochs(
    epochs_data,
    reference_cov,
    threshold=None,
    engine="auto",
    spatial_shield: bool = True,
    signal_type: str = "eeg",
):
    resolved = ensure_engine(engine)
    if resolved == "torch":
        return clean_epochs_batched_torch(
            epochs_data,
            reference_cov,
            threshold=threshold,
            spatial_shield=spatial_shield,
            signal_type=signal_type,
        )

    if threshold is None:
        raise ValueError("threshold must be provided for deartifacting.")

    # Reconstruct data
    cleaned_epochs = np.zeros_like(epochs_data)
    artefact_epochs = np.zeros_like(epochs_data)

    thresh_arr = np.asarray(threshold, dtype=np.float64)
    is_per_epoch = thresh_arr.ndim > 0
    if is_per_epoch and thresh_arr.shape != (len(epochs_data),):
        raise ValueError(
            f"Per-epoch threshold shape {thresh_arr.shape} must match n_epochs "
            f"({len(epochs_data)})."
        )

    ref_d = 0.5 * (
        np.asarray(reference_cov, dtype=np.float64)
        + np.asarray(reference_cov, dtype=np.float64).T
    )
    n_ch = ref_d.shape[0]
    ref_scale = float(np.trace(ref_d)) / n_ch
    if np.isfinite(ref_scale) and ref_scale > 0.0:
        amp_scale = float(np.sqrt(ref_scale))
        ref_u = ref_d / ref_scale
    else:
        amp_scale = 1.0
        ref_u = ref_d

    enable_shield = (
        bool(spatial_shield)
        and (str(signal_type).lower() in ("eeg", "meg"))
        and (n_ch >= 8)
    )
    v6, v9 = (
        precompute_spatial_shield_bases(ref_u) if enable_shield else (None, None)
    )

    for e, epoch_data in enumerate(epochs_data):
        thresh_e = float(thresh_arr[e]) if is_per_epoch else float(thresh_arr)
        ep_u = np.asarray(epoch_data, dtype=np.float64) / amp_scale
        covariance = shrink_epoch_covariance(np.cov(ep_u), ref_u)
        eigenvalues, eigenvectors = _scale_invariant_eigh(
            covariance, ref_u, check_finite=True
        )

        artefact_u = reconstruct_epoch_artifact_with_shield(
            ep_u,
            eigenvalues,
            eigenvectors,
            ref_u,
            thresh_e,
            v6=v6,
            v9=v9,
            enable_spatial_shield=enable_shield,
        )
        artefact_data = artefact_u * amp_scale

        artefact_epochs[e] = artefact_data
        cleaned_epochs[e] = epoch_data - artefact_data

    return (cleaned_epochs, artefact_epochs)
