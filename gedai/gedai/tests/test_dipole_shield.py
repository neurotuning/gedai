"""Unit tests for DipoleGOF cortical vs. ocular dipole shield."""

import mne
import numpy as np
import pytest

from gedai import AdaptiveMultibandGedai, Gedai
from gedai.covariance.covariance import _resolve_reference_and_cov
from gedai.gedai._shield import (
    _local_dipole_forward,
    _resolve_elec_coords_als,
    build_dipole_shield,
    reconstruct_epoch_artifact_with_shield,
)


CH_19 = [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T7",
    "T8",
    "P7",
    "P8",
    "Fz",
    "Cz",
    "Pz",
]


def test_build_dipole_shield_shapes_and_fallbacks():
    """Verify DipoleShield shapes, variance ranks, and graceful fallbacks."""
    info = mne.create_info(ch_names=CH_19, sfreq=200.0, ch_types="eeg")
    cov, ref_spec = _resolve_reference_and_cov("leadfield", info, reference="average")
    gain_full = ref_spec["gain_full"]
    assert gain_full is not None
    assert gain_full.shape[0] == len(CH_19)
    assert gain_full.shape[1] % 3 == 0

    shield = build_dipole_shield(
        gain_full,
        info,
        cov.data,
        signal_type="eeg",
        reference_mode=ref_spec["mode"],
        ref_spec=ref_spec,
    )
    assert shield is not None
    n_ch = len(CH_19)
    assert shield["Q_cortex_flat"].shape == (n_ch, gain_full.shape[1])
    assert shield["Q_eye_flat"].shape == (n_ch, 36)
    assert 1 <= shield["r90"] <= n_ch - 2
    assert shield["r90"] <= shield["r95"] <= n_ch - 2
    assert shield["V_r90"].shape == (n_ch, shield["r90"])
    assert shield["V_r95"].shape == (n_ch, shield["r95"])

    # Orthonormality of non-zero columns in first cortical vertex block
    q0 = shield["Q_cortex_flat"][:, :3]
    gram0 = q0.T @ q0
    np.testing.assert_allclose(gram0, np.eye(3), atol=1e-10)

    # Graceful fallbacks: < 8 channels, MEG, None gain_full
    info_small = mne.create_info(ch_names=CH_19[:6], sfreq=200.0, ch_types="eeg")
    cov_small, spec_small = _resolve_reference_and_cov("leadfield", info_small)
    assert build_dipole_shield(spec_small["gain_full"], info_small, cov_small.data) is None
    assert build_dipole_shield(gain_full, info, cov.data, signal_type="meg") is None
    assert build_dipole_shield(None, info, cov.data, signal_type="eeg") is None


def test_dipole_shield_protects_cortical_rejects_ocular_above_g_ep():
    """Verify DipoleGOF protects high-amplitude cortical dipole while rejecting ocular blink."""
    rng = np.random.default_rng(7)
    info = mne.create_info(ch_names=CH_19, sfreq=200.0, ch_types="eeg")
    cov, ref_spec = _resolve_reference_and_cov("leadfield", info, reference="average")
    ref_arr = cov.data.copy()
    tr = float(np.trace(ref_arr))
    ref_arr = ref_arr / tr
    ref_arr = 0.95 * ref_arr + 0.05 * (1.0 / len(CH_19)) * np.eye(len(CH_19))
    ref_arr = 0.5 * (ref_arr + ref_arr.T)

    shield = build_dipole_shield(
        ref_spec["gain_full"],
        info,
        cov.data,
        signal_type="eeg",
        reference_mode=ref_spec["mode"],
        ref_spec=ref_spec,
    )
    assert shield is not None

    n_ch = len(CH_19)
    n_t = 200
    t = np.arange(n_t) / 200.0
    osc = np.sin(2.0 * np.pi * 10.0 * t)
    # Build orthonormal background + strong target component with ev_ep_r > 32
    q_orth, _ = np.linalg.qr(rng.standard_normal((n_ch, n_ch)))

    # Case 1: Strong cortical dipole (from template cortical subspace)
    cort_pat = shield["Q_cortex_flat"][:, 300]
    cort_pat = cort_pat - cort_pat.mean()
    cort_pat /= np.linalg.norm(cort_pat)
    w_cort = np.linalg.solve(ref_arr, cort_pat)
    # Make evecs matrix where column 0 matches cort_pat
    evecs = q_orth.copy()
    evecs[:, 0] = w_cort
    evals = np.ones(n_ch, dtype=np.float64) * 1e-4
    evals[0] = 0.01  # ev_ep_r = 100 >> 32, threshold = 0.005 -> ev_r = 2.0
    ep_cort = np.outer(cort_pat, 50.0 * osc)

    art_cort_no_shield = reconstruct_epoch_artifact_with_shield(
        ep_cort, evals, evecs, ref_arr, threshold=0.005, enable_spatial_shield=True, dipole_shield=None
    )
    art_cort_with_shield = reconstruct_epoch_artifact_with_shield(
        ep_cort, evals, evecs, ref_arr, threshold=0.005, enable_spatial_shield=True, dipole_shield=shield
    )
    # Without DipoleGOF, ev_ep_r=100 exceeds g_ep<=32 cutoff so component is fully removed
    # With DipoleGOF, gof_c~1.0 >> gof_e protects cortical dipole (near zero artifact removed)
    assert np.linalg.norm(art_cort_no_shield) > 0.8 * np.linalg.norm(ep_cort)
    assert np.linalg.norm(art_cort_with_shield) < 0.05 * np.linalg.norm(ep_cort)

    # Case 2: Strong anterior ocular blink dipole
    r_elec = _resolve_elec_coords_als(info)
    assert r_elec is not None
    g_blink = _local_dipole_forward(r_elec, np.array([0.092, 0.0, 0.001]))[:, 0]
    g_blink = g_blink - g_blink.mean()
    g_blink /= np.linalg.norm(g_blink)
    w_blink = np.linalg.solve(ref_arr, g_blink)
    evecs_b = q_orth.copy()
    evecs_b[:, 0] = w_blink
    ep_blink = np.outer(g_blink, 50.0 * osc)

    art_blink = reconstruct_epoch_artifact_with_shield(
        ep_blink, evals, evecs_b, ref_arr, threshold=0.005, enable_spatial_shield=True, dipole_shield=shield
    )
    # Ocular dipole has high gof_e so DipoleGOF does NOT shield it
    assert np.linalg.norm(art_blink) > 0.8 * np.linalg.norm(ep_blink)


def test_dipole_shield_channel_permutation_invariance_and_torch_parity():
    """Verify channel permutation invariance and NumPy vs Torch parity with DipoleGOF."""
    torch = pytest.importorskip("torch")
    _ = torch

    rng = np.random.default_rng(123)
    n_ch = len(CH_19)
    sfreq = 200.0
    n_t = 1200
    t = np.arange(n_t) / sfreq
    ch_names_perm = list(reversed(CH_19))

    info1 = mne.create_info(ch_names=CH_19, sfreq=sfreq, ch_types="eeg")
    info2 = mne.create_info(ch_names=ch_names_perm, sfreq=sfreq, ch_types="eeg")

    cov1, spec1 = _resolve_reference_and_cov("leadfield", info1, reference="average")
    cov2, spec2 = _resolve_reference_and_cov("leadfield", info2, reference="average")
    s1 = build_dipole_shield(spec1["gain_full"], info1, cov1.data, ref_spec=spec1)
    s2 = build_dipole_shield(spec2["gain_full"], info2, cov2.data, ref_spec=spec2)
    assert s1 is not None and s2 is not None
    assert s1["r90"] == s2["r90"]
    assert s1["r95"] == s2["r95"]

    data = rng.standard_normal((n_ch, n_t)) * 5e-6 + np.sin(2 * np.pi * 10 * t) * 10e-6
    data[0, 200:300] += 80e-6  # frontal artifact on Fp1
    raw = mne.io.RawArray(data, info1, verbose=False)

    g_np = Gedai(engine="numpy", spatial_shield=True)
    g_np.fit_raw(raw.copy(), duration=1.0, verbose=False)
    assert g_np._dipole_shield is not None
    out_np = g_np.transform_raw(raw.copy(), verbose=False).get_data()

    g_th = Gedai(engine="torch", spatial_shield=True)
    g_th.fit_raw(raw.copy(), duration=1.0, verbose=False)
    out_th = g_th.transform_raw(raw.copy(), verbose=False).get_data()
    np.testing.assert_allclose(out_np, out_th, atol=1e-10)

    amb = AdaptiveMultibandGedai(wavelet_level=2, broadband_pass=True, engine="numpy")
    amb.fit_raw(raw.copy(), n_jobs=1, verbose=False)
    assert amb._dipole_shield is not None
    out_amb = amb.transform_raw(raw.copy(), n_jobs=1, verbose=False).get_data()
    assert out_amb.shape == data.shape
