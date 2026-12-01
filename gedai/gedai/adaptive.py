import mne
import numpy as np
from joblib import Parallel, delayed
from mne.io import BaseRaw

from gedai.gedai._utils import (
    _append_raw_annotations,
    _apply_eeg_reference,
    _check_bad_channel_threshold,
    _check_fit_info,
    _check_on_bad_channel,
    _detect_signal_type,
    _ensure_wavelet_low_cutoff,
    _format_summary_table,
    _interpolate_bad_channels,
    _prepare_raw_fit,
    _prepare_raw_transform,
    _run_two_pass_bad_channel_detection,
)

from ..covariance.covariance import _resolve_reference_and_cov
from ..metrics.enova import (
    annotate_bad_epochs,
    compute_composite_sensai,
    compute_enova_per_channel,
    compute_enova_per_epoch,
)
from ..utils._checks import (
    _check_n_jobs,
    _check_type,
    _ensure_strength,
    ensure_engine,
)
from ..utils._docs import fill_doc
from ..utils.logs import logger, verbose
from ..wavelet.transform import (
    _apply_wavelet_highpass_prefilter,
    _modwt_haar_single_band,
    compute_wavelet_level,
)
from ._band_z3 import compute_band_z3_scales
from ._shield import build_dipole_shield
from .gedai import (
    Gedai,
    _check_bad_epoch_threshold,
    _check_smoothing_window,
    _clean_continuous_dual_stream,
    _get_channel_multiplier,
    _validate_reference_cov_arg,
)


def _compute_wavelet_parameters(
    sfreq, level, cycles_per_wavelet, n_channels=None, n_times=None
):
    """Compute wavelet band metadata matching MODWT ordering."""
    _check_type(cycles_per_wavelet, (float, int), "cycles_per_wavelet")
    if cycles_per_wavelet <= 0:
        raise ValueError(
            f"cycles_per_wavelet must be strictly positive, got {cycles_per_wavelet}"
        )
    if level < 0:
        raise ValueError(f"wavelet_level must be >= 0, got {level}")

    # In MODWT: Band 0 is the finest detail D1 [sfreq/4, sfreq/2],
    # ...; Band level is approx [0, sfreq/2^(level+1)].
    wavelet_parameters = []
    for band_index in range(level + 1):
        if band_index == level:
            fmin = 0.0
            fmax = sfreq / (2 ** (level + 1))
            lower_freq = fmax if level >= 1 else sfreq / (2 ** (level + 2))
        else:
            fmin = sfreq / (2 ** (band_index + 2))
            fmax = sfreq / (2 ** (band_index + 1))
            lower_freq = fmin

        target_duration = 1.0 / max(lower_freq, 0.01) * cycles_per_wavelet
        n_samples = max(2, int(round(target_duration * sfreq)))

        # Ensure at least k*C samples to avoid rank deficiency and
        # ill-conditioning in high-density arrays
        if n_channels is not None:
            k_mult = _get_channel_multiplier()
            min_samples = int(np.ceil(k_mult * n_channels))
            if n_times is not None:
                min_samples = min(min_samples, n_times)
            n_samples = max(n_samples, min_samples)
        if n_times is not None:
            n_samples = min(n_samples, n_times)
        target_duration = n_samples / sfreq

        wavelet_parameters.append(
            {
                "band_index": band_index,
                "fmin": fmin,
                "fmax": fmax,
                "duration": target_duration,
                "n_samples": n_samples,
                "ignore": False,
            }
        )
    return wavelet_parameters


@fill_doc
class AdaptiveMultibandGedai:
    """Adaptive Multiband Generalized Eigenvalue De-Artifacting Instrument.

    A extension of :class:`~gedai.gedai.MultibandGedai` that uses
    adaptive window lengths for each wavelet band to ensure
    wavelet decomposition has enough cycles for accurate decomposition.

    See :footcite:`Ros2025`.

    .. note::
        Since different epoch lengths are used for each wavelet band,
        it is not possible to fit the model using :class:`~mne.Epochs`.
        If you want to use epochs, consider using  :class:`~gedai.gedai.MultibandGedai`
        instead, which uses fixed epoch lengths across all wavelet bands.

    .. warning::
        For EEG channels, Gedai will set average reference internally
        to match the leadfield covariance reference.
        Gedai will not modify the input data in-place, but will create
        copies when necessary to ensure the original data remains unchanged.

    Parameters
    ----------
    %(wavelet_type)s
    wavelet_level : int or 'auto'
        The wavelet decomposition level. If 'auto', automatically computed from sfreq.
    %(cycles_per_wavelet)s
    broadband_pass : bool
        Whether to run an initial broadband GED pass before multiband
        wavelet decomposition.
    %(engine)s

    Attributes
    ----------
    fit_metrics_ : dict | None
        Optimization metrics populated after fitting (for example,
        ``"sensai_score"``), or ``None`` before fitting.
    metrics_ : dict | None
        Cleaning metrics populated after transforming (including
        ``"sensai_score"``, ``"mean_enova"``, ``"enova_per_epoch"``,
        and ``"enova_per_channel"``), or ``None`` before transforming.

    Notes
    -----
    Following MNE-Python conventions, inputs are expected in standard SI units
    (Volts for EEG; Tesla or Tesla/m for MEG). Internally, the reference
    covariance is trace-matched to the data covariance so fitted thresholds and
    cleaned outputs are invariant to uniform input amplitude rescaling
    (e.g., Volts versus microvolts).

    References
    ----------
    .. footbibliography::
    """

    def __init__(
        self,
        wavelet_type="haar",
        wavelet_level="auto",
        cycles_per_wavelet=10,
        broadband_pass=True,
        engine="auto",
        spatial_shield: bool = True,
        band_z3_adapt: bool = True,
    ):
        if wavelet_level != "auto":
            _check_type(wavelet_level, (int,), "wavelet_level")
        _check_type(wavelet_type, (str,), "wavelet_type")
        _check_type(cycles_per_wavelet, (int,), "cycles_per_wavelet")
        _check_type(broadband_pass, (bool,), "broadband_pass")

        self.wavelet_type = wavelet_type
        self._wavelet_level = wavelet_level
        self.cycles_per_wavelet = cycles_per_wavelet
        self.broadband_pass = broadband_pass
        self.engine = ensure_engine(engine)
        self.spatial_shield = bool(spatial_shield)
        self.band_z3_adapt = bool(band_z3_adapt)

        self.fitted = False
        self._info = None

        self._wavelets_fits = None
        self._reference_cov = None
        self._wavelet_low_cutoff = None
        self._actual_wavelet_level = None
        self._broadband_model = None
        self.fit_metrics_ = None
        self.metrics_ = None
        self._fitted_raw_ref = None
        self._fitted_raw_id = None
        self._fitted_raw_shape = None
        self._fitted_raw_ch_names = None
        self._fitted_raw_bads = None
        self._cached_broadband_data = None
        self._cached_prefiltered_data = None
        self._on_bad_channel = "exclude"
        self._bad_channel_threshold = None
        self.bad_channels_ = []
        self.detected_bad_channels_ = []
        self.flat_channels_ = []
        self.flat_reference_channels_ = []
        self.noisy_channels_ = []
        self.enova_per_channel_ = None
        self.bad_epochs_ = None
        self._reference = "average"
        self._ref_spec = None
        self._reference_cov_arg = "leadfield"
        self._smoothing_window = None
        self._dipole_shield = None

    def _clone_unfitted(self):
        """Return an unfitted clone with the same initialization settings."""
        return AdaptiveMultibandGedai(
            wavelet_type=self.wavelet_type,
            wavelet_level=self._wavelet_level,
            cycles_per_wavelet=self.cycles_per_wavelet,
            broadband_pass=self.broadband_pass,
            engine=self.engine,
            spatial_shield=self.spatial_shield,
            band_z3_adapt=self.band_z3_adapt,
        )

    @property
    def wavelet_level(self):
        """Wavelet level (integer level if fitted, or configured setting)."""
        if self.fitted and self._actual_wavelet_level is not None:
            return self._actual_wavelet_level
        return self._wavelet_level

    @wavelet_level.setter
    def wavelet_level(self, value):
        if value != "auto":
            _check_type(value, (int,), "wavelet_level")
        self._wavelet_level = value

    def _check_fit(self):
        """Check if the Gedai is fitted."""
        if not self.fitted:
            raise RuntimeError(
                f"Gedai must be fitted before using {self.__class__.__name__}"
            )
        assert self._wavelets_fits is not None
        for wavelet_fit in self._wavelets_fits:
            if not wavelet_fit["ignore"]:
                wavelet_fit["model"]._check_fit()
        assert self._reference_cov is not None
        assert self._wavelet_low_cutoff is not None

    def _check_unfitted(self):
        """Check if the Gedai is unfitted."""
        if self.fitted:
            raise RuntimeError(
                f"Gedai must be unfitted before using {self.__class__.__name__}."
            )
        assert self._wavelets_fits is None
        assert self._reference_cov is None
        assert self._wavelet_low_cutoff is None

    @fill_doc
    @verbose
    def fit_raw(
        self,
        raw: BaseRaw,
        picks: list | str = "eeg",
        overlap: float = 0.5,
        reject_by_annotation: bool | None = False,
        reference_cov: str | mne.Covariance | mne.Forward = "leadfield",
        sensai_method: str = "optimize",
        strength: float | str = "auto",
        sensai_tol: float = 0.1,
        wavelet_low_cutoff: str | float | None = 0.1,
        n_pc: int | str = "auto",
        n_jobs: int = None,
        verbose: str | None = None,
        engine: str | None = None,
        on_bad_channel: str = "exclude",
        bad_channel_threshold: float | str | None = None,
        reference: str | None = "average",
        smoothing_window: float | None = None,
    ):
        """Fit the model to raw data.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            The raw data to fit the model to.
        %(picks)s
        %(overlap)s
        %(reject_by_annotation)s
        %(reference_cov)s
        %(sensai_method)s
        %(strength)s
        %(sensai_tol)s
        %(wavelet_low_cutoff)s
        %(n_pc)s
        %(n_jobs)s
        %(verbose)s
        engine : str | None
            Computation engine ('numpy', 'torch', or 'auto'). If None, uses
            the engine specified at initialization.
        %(on_bad_channel)s
        %(bad_channel_threshold)s
        %(reference)s
        %(smoothing_window)s
        """
        self._check_unfitted()
        _check_type(raw, (BaseRaw,), "raw")
        _check_type(overlap, (float, int), "overlap")
        current_engine = ensure_engine(engine) if engine is not None else self.engine
        if not (0 <= overlap < 1):
            raise ValueError(f"overlap must be between 0 and 1, got {overlap}")
        _check_type(reject_by_annotation, (bool,), "reject_by_annotation")
        _validate_reference_cov_arg(reference_cov)
        _check_type(sensai_method, (str,), "sensai_method")
        resolved_strength = _ensure_strength(strength)
        _check_type(sensai_tol, (float, int), "sensai_tol")
        if sensai_tol <= 0:
            raise ValueError(f"sensai_tol must be > 0, got {sensai_tol}")
        resolved_smooth = _check_smoothing_window(smoothing_window)
        n_jobs = _check_n_jobs(n_jobs)
        on_bad_channel = _check_on_bad_channel(on_bad_channel)
        resolved_bad_thresh = _check_bad_channel_threshold(bad_channel_threshold)

        if resolved_bad_thresh is not None:
            _run_two_pass_bad_channel_detection(
                self,
                raw,
                fit_method_name="fit_raw",
                transform_method_name="transform_raw",
                picks=picks,
                on_bad_channel=on_bad_channel,
                threshold=resolved_bad_thresh,
                fit_kwargs=dict(
                    overlap=overlap,
                    reject_by_annotation=reject_by_annotation,
                    reference_cov=reference_cov,
                    sensai_method=sensai_method,
                    strength=strength,
                    sensai_tol=sensai_tol,
                    wavelet_low_cutoff=wavelet_low_cutoff,
                    n_pc=n_pc,
                    n_jobs=n_jobs,
                    verbose=verbose,
                    engine=current_engine,
                    reference=reference,
                    smoothing_window=resolved_smooth,
                ),
                transform_kwargs=dict(
                    overlap=overlap,
                    n_jobs=n_jobs,
                    engine=current_engine,
                ),
            )
            return

        raw_fit, excluded_bads = _prepare_raw_fit(
            raw,
            picks,
            on_bad_channel=on_bad_channel,
            return_bads=True,
            apply_reference=False,
        )
        sfreq = raw_fit.info["sfreq"]

        cov, ref_spec = _resolve_reference_and_cov(
            reference_cov, raw_fit.info, reference=reference
        )
        _apply_eeg_reference(raw_fit, ref_spec)
        if ref_spec.get("is_external_ref", False):
            logger.info(
                "Aligned leadfield to external recording reference '%s'.",
                ref_spec.get("external_ref_label", ""),
            )
        wavelet_low_cutoff = _ensure_wavelet_low_cutoff(
            wavelet_low_cutoff, raw_fit.info["highpass"]
        )

        # Single-stage pre-broadband wavelet high-pass pre-filter (or global
        # channel mean centering when wavelet_low_cutoff <= 0)
        if wavelet_low_cutoff > 0:
            logger.info(
                f"Applying wavelet HP pre-filter (sub-{wavelet_low_cutoff:.2f} Hz)..."
            )
            raw_fit._data = _apply_wavelet_highpass_prefilter(
                raw_fit._data,
                sfreq,
                lowcut_hz=wavelet_low_cutoff,
                engine=current_engine,
            )
        else:
            raw_fit._data = raw_fit._data - np.mean(
                raw_fit._data, axis=1, keepdims=True
            )
        prefiltered_data = raw_fit.get_data(verbose=False).copy()

        # Automatic wavelet level calculation adaptively matching low cutoff
        if self.wavelet_level == "auto":
            actual_wavelet_level = compute_wavelet_level(
                sfreq,
                lowcut_hz=wavelet_low_cutoff if wavelet_low_cutoff > 0 else 0.5,
                n_times=raw_fit.n_times,
                cycles_per_wavelet=self.cycles_per_wavelet,
            )
        else:
            actual_wavelet_level = self.wavelet_level
        self._actual_wavelet_level = actual_wavelet_level

        wavelet_parameters = _compute_wavelet_parameters(
            sfreq,
            actual_wavelet_level,
            cycles_per_wavelet=self.cycles_per_wavelet,
            n_channels=len(raw_fit.ch_names),
            n_times=raw_fit.n_times,
        )

        # Continuous band-local Z3 & subspace adaptation (GEDAI_compute_band_z3_scales)
        signal_type = _detect_signal_type(raw_fit.info)
        dipole_shield = (
            build_dipole_shield(
                ref_spec.get("gain_full"),
                raw_fit.info,
                cov.data,
                signal_type=signal_type,
                reference_mode=ref_spec["mode"],
                ref_spec=ref_spec,
            )
            if self.spatial_shield and signal_type == "eeg"
            else None
        )
        self._dipole_shield = dipole_shield
        band_z3_info = (
            compute_band_z3_scales(
                raw_fit.get_data(verbose=False),
                sfreq=sfreq,
                ref_cov=cov.data,
                strength=strength,
                signal_type=signal_type,
                actual_wavelet_level=actual_wavelet_level,
                wavelet_parameters=wavelet_parameters,
                wavelet_low_cutoff=wavelet_low_cutoff,
                engine=current_engine,
            )
            if self.band_z3_adapt
            else None
        )
        bb_strength = (
            band_z3_info["bb_strength"] if band_z3_info is not None else resolved_strength
        )
        bb_nm_override = (
            band_z3_info["bb_nm_override"] if band_z3_info is not None else None
        )

        # Broadband pre-cleaning pass if requested
        bb_bounds = (-4.0, 8.0) if signal_type == "meg" else (-4.0, 12.0)
        if self.broadband_pass:
            logger.info("Running broadband GEDAI pass...")
            broadband_duration = 1.0
            k_mult = _get_channel_multiplier()
            min_bb_samples = min(
                int(np.ceil(k_mult * len(raw_fit.ch_names))), raw_fit.n_times
            )
            broadband_duration = max(broadband_duration, min_bb_samples / sfreq)
            broadband_model = Gedai(
                engine=current_engine, spatial_shield=self.spatial_shield
            )
            broadband_model._noise_multiplier_override = bb_nm_override
            broadband_model._dipole_shield = dipole_shield
            broadband_model.fit_raw(
                raw_fit,
                picks="all",
                duration=broadband_duration,
                overlap=overlap,
                reject_by_annotation=reject_by_annotation,
                reference_cov=cov.copy(),
                sensai_method=sensai_method,
                strength=bb_strength,
                sensai_bounds=bb_bounds,
                sensai_tol=sensai_tol,
                highpass_prefilter=None,
                n_pc=n_pc,
                n_jobs=n_jobs,
                verbose=verbose,
                reference="none",
                smoothing_window=resolved_smooth,
            )
            raw_for_multiband = broadband_model.transform_raw(
                raw_fit, overlap=overlap, n_jobs=n_jobs, verbose=False
            )
            self._broadband_model = broadband_model
        else:
            raw_for_multiband = raw_fit

        raw_data_fit = raw_for_multiband.get_data(verbose=False)

        def _band_strength(p):
            if band_z3_info is not None:
                return band_z3_info["band_strengths"].get(
                    int(p["band_index"]), resolved_strength
                )
            return resolved_strength

        def _band_nm(p):
            if band_z3_info is not None:
                return band_z3_info["band_nm_overrides"].get(int(p["band_index"]))
            return None

        def _band_cached(p):
            if band_z3_info is not None and not self.broadband_pass:
                return band_z3_info["band_cache"].get(int(p["band_index"]))
            return None

        if n_jobs == 1 or len(wavelet_parameters) <= 1:
            wavelets_fits = [
                self._fit_wavelet_band(
                    p,
                    raw_data_fit,
                    raw_fit.info,
                    raw_for_multiband.n_times,
                    sfreq,
                    actual_wavelet_level,
                    wavelet_low_cutoff,
                    cov,
                    sensai_method,
                    _band_strength(p),
                    sensai_tol=sensai_tol,
                    n_pc=n_pc,
                    smoothing_window=resolved_smooth,
                    nm_override=_band_nm(p),
                    precomputed_band_data=_band_cached(p),
                    dipole_shield=dipole_shield,
                )
                for p in wavelet_parameters
            ]
        else:
            wavelets_fits = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(self._fit_wavelet_band)(
                    p,
                    raw_data_fit,
                    raw_fit.info,
                    raw_for_multiband.n_times,
                    sfreq,
                    actual_wavelet_level,
                    wavelet_low_cutoff,
                    cov,
                    sensai_method,
                    _band_strength(p),
                    sensai_tol=sensai_tol,
                    n_pc=n_pc,
                    smoothing_window=resolved_smooth,
                    nm_override=_band_nm(p),
                    precomputed_band_data=_band_cached(p),
                    dipole_shield=dipole_shield,
                )
                for p in wavelet_parameters
            )

        self.fitted = True
        self._info = raw_fit.info.copy()
        self._reference_cov = cov
        self._wavelets_fits = wavelets_fits
        self._wavelet_low_cutoff = wavelet_low_cutoff

        # Cache reference and intermediate data for fast transform_raw on the
        # fitted signal
        self._fitted_raw_ref = raw
        self._fitted_raw_id = id(raw)
        self._fitted_raw_shape = raw._data.shape if hasattr(raw, "_data") else None
        self._fitted_raw_ch_names = list(raw.ch_names)
        self._fitted_raw_bads = tuple(raw.info["bads"])
        self._cached_broadband_data = raw_data_fit
        self._cached_prefiltered_data = prefiltered_data

        sensai_scores = [
            wf["model"].fit_metrics_["sensai_score"]
            for wf in wavelets_fits
            if not wf.get("ignore", False) and wf.get("model") is not None
        ]
        self.fit_metrics_ = {
            "sensai_score": float(np.mean(sensai_scores)) if sensai_scores else 0.0,
            "wavelets_fits": wavelets_fits,
            "band_z3_info": (
                {
                    k: v
                    for k, v in band_z3_info.items()
                    if k != "band_cache"
                }
                if band_z3_info is not None
                else None
            ),
        }
        self._on_bad_channel = on_bad_channel
        self._bad_channel_threshold = None
        self._reference = ref_spec["mode"]
        self._ref_spec = ref_spec
        self._reference_cov_arg = (
            reference_cov
            if isinstance(reference_cov, (str, mne.Forward))
            else "leadfield"
        )
        self._smoothing_window = resolved_smooth
        self.bad_channels_ = list(excluded_bads)
        self.detected_bad_channels_ = []
        self.flat_channels_ = []
        self.flat_reference_channels_ = []
        self.noisy_channels_ = []
        self.enova_per_channel_ = None
        self.bad_epochs_ = None

    def _fit_wavelet_band(
        self,
        wavelet_parameter,
        raw_data_fit,
        raw_fit_info,
        n_times,
        sfreq,
        actual_wavelet_level,
        wavelet_low_cutoff,
        cov,
        sensai_method,
        strength,
        sensai_tol=0.1,
        n_pc="auto",
        engine=None,
        smoothing_window=None,
        nm_override=None,
        precomputed_band_data=None,
        dipole_shield=None,
    ):
        """Fit a single adaptive wavelet band model."""
        current_engine = ensure_engine(engine) if engine is not None else self.engine
        w = wavelet_parameter["band_index"]
        fmin = wavelet_parameter["fmin"]
        fmax = wavelet_parameter["fmax"]
        target_duration = wavelet_parameter["duration"]

        if wavelet_low_cutoff >= 0.5 and fmax <= wavelet_low_cutoff:
            return {
                "band_index": w,
                "fmin": fmin,
                "fmax": fmax,
                "model": None,
                "duration": target_duration,
                "n_samples": wavelet_parameter["n_samples"],
                "ignore": True,
                "sensai_bounds": (0.0, 12.0),
                "enova": 0.0,
                "band_data": None,
            }

        if precomputed_band_data is not None:
            band_data = precomputed_band_data
        else:
            band_data = _modwt_haar_single_band(
                raw_data_fit.T, actual_wavelet_level, w, engine=current_engine
            )

        epoch_samples = wavelet_parameter["n_samples"]
        if epoch_samples % 2 != 0:
            epoch_samples += 1
        n_ep = raw_data_fit.shape[1] // epoch_samples

        duration = epoch_samples / sfreq

        signal_type = _detect_signal_type(raw_fit_info)
        center_freq = (fmin + fmax) / 2.0
        lowcut = wavelet_low_cutoff
        min_thresh = -6.0 if (min(lowcut, fmax / 2.0) <= center_freq <= 60.0) else 0.0
        max_thresh = 8.0 if signal_type == "meg" else 12.0
        band_bounds = (min_thresh, max_thresh)

        model = Gedai(engine=current_engine, spatial_shield=self.spatial_shield)
        model._is_wavelet_band = True
        model._noise_multiplier_override = nm_override
        model._dipole_shield = dipole_shield
        if smoothing_window is not None:
            model._fit_continuous_band_array(
                band_data,
                raw_fit_info,
                cov=cov,
                duration=duration,
                sensai_method=sensai_method,
                strength=strength,
                sensai_bounds=band_bounds,
                sensai_tol=sensai_tol,
                n_pc=n_pc,
                engine=current_engine,
                n_jobs=1,
                smoothing_window=smoothing_window,
            )
        else:
            if n_ep > 0:
                band_epochs_data = (
                    band_data[:, : n_ep * epoch_samples]
                    .reshape(raw_fit_info["nchan"], n_ep, epoch_samples)
                    .transpose(1, 0, 2)
                )
            else:
                band_epochs_data = band_data[np.newaxis, :, :]

            wavelet_epochs = mne.EpochsArray(
                band_epochs_data,
                raw_fit_info,
                tmin=0.0,
                proj=False,
                verbose=False,
            )

            model.fit_epochs(
                wavelet_epochs,
                picks="all",
                reference_cov=cov.copy(),
                sensai_method=sensai_method,
                strength=strength,
                sensai_bounds=band_bounds,
                sensai_tol=sensai_tol,
                n_pc=n_pc,
                n_jobs=1,
                verbose=False,
                reference="none",
            )

        sensai_score = model.fit_metrics_["sensai_score"] if model.fit_metrics_ else 0.0

        return {
            "band_index": w,
            "fmin": fmin,
            "fmax": fmax,
            "model": model,
            "duration": duration,
            "n_samples": epoch_samples,
            "ignore": False,
            "sensai_bounds": band_bounds,
            "sensai": sensai_score,
            "enova": 0.0,
            "band_data": band_data,
        }

    @fill_doc
    @verbose
    def transform_raw(
        self,
        raw: BaseRaw,
        overlap: float = 0.5,
        n_jobs: int = None,
        verbose: str | None = None,
        engine: str | None = None,
        interpolate_bads: bool = False,
        compute_metrics: bool = True,
        bad_epoch_threshold: float | None = None,
    ) -> BaseRaw:
        """Apply the Adaptive Multiband GEDAI transform to raw data.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            The raw data to transform.
        %(overlap)s
        %(n_jobs)s
        %(verbose)s
        engine : str | None
            Computation engine ('numpy', 'torch', or 'auto'). If None, uses
            the engine specified at initialization.
        %(interpolate_bads)s
        %(compute_metrics)s
        %(bad_epoch_threshold)s

        Returns
        -------
        raw_transformed : mne.io.BaseRaw
            The transformed raw data.
        """
        self._check_fit()
        _check_type(raw, (BaseRaw,), "raw")
        _check_type(overlap, (float, int), "overlap")
        _check_type(interpolate_bads, (bool,), "interpolate_bads")
        _check_type(compute_metrics, (bool,), "compute_metrics")
        bad_ep_thresh = _check_bad_epoch_threshold(bad_epoch_threshold)
        current_engine = ensure_engine(engine) if engine is not None else self.engine
        if not (0 <= overlap < 1):
            raise ValueError(f"overlap must be between 0 and 1, got {overlap}")
        n_jobs = _check_n_jobs(n_jobs)

        _check_fit_info(self, raw)
        raw_transform = _prepare_raw_transform(
            raw,
            self.ch_names,
            on_bad_channel=self._on_bad_channel,
            excluded_bads=self.bad_channels_,
            apply_reference=False,
        )
        _apply_eeg_reference(raw_transform, self._ref_spec)
        sfreq = raw_transform.info["sfreq"]

        need_orig = compute_metrics or bad_ep_thresh is not None
        # Check if transforming the exact same raw instance that was just fitted
        is_same_raw = (
            getattr(self, "_fitted_raw_ref", None) is raw
            and getattr(self, "_cached_broadband_data", None) is not None
            and getattr(self, "_cached_prefiltered_data", None) is not None
            and getattr(self, "_fitted_raw_bads", None) == tuple(raw.info["bads"])
        )

        if is_same_raw:
            orig_data = self._cached_prefiltered_data
            raw_data = self._cached_broadband_data
        else:
            # Mirror the single-stage high-pass pre-filtering (or mean centering)
            # applied during fit_raw
            if self._wavelet_low_cutoff is not None and self._wavelet_low_cutoff > 0:
                raw_transform._data = _apply_wavelet_highpass_prefilter(
                    raw_transform._data,
                    sfreq,
                    lowcut_hz=self._wavelet_low_cutoff,
                    engine=current_engine,
                )
            else:
                raw_transform._data = raw_transform._data - np.mean(
                    raw_transform._data, axis=1, keepdims=True
                )

            orig_data = (
                raw_transform.get_data(verbose=False).copy() if need_orig else None
            )

            if self.broadband_pass and self._broadband_model is not None:
                raw_input = self._broadband_model.transform_raw(
                    raw_transform,
                    overlap=overlap,
                    n_jobs=n_jobs,
                    verbose=False,
                    engine=current_engine,
                    compute_metrics=False,
                )
            else:
                raw_input = raw_transform

            raw_data = raw_input.get_data(verbose=False)

        _, n_times = raw_data.shape

        actual_level = self._actual_wavelet_level or self.wavelet_level

        if n_jobs == 1 or len(self._wavelets_fits) <= 1:
            band_results = [
                self._transform_wavelet_band(
                    wf,
                    raw_data,
                    sfreq,
                    actual_level,
                    is_same_raw=is_same_raw,
                    engine=current_engine,
                    compute_metrics=compute_metrics,
                )
                for wf in self._wavelets_fits
            ]
        else:
            band_results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(self._transform_wavelet_band)(
                    wf,
                    raw_data,
                    sfreq,
                    actual_level,
                    is_same_raw=is_same_raw,
                    engine=current_engine,
                    compute_metrics=compute_metrics,
                )
                for wf in self._wavelets_fits
            )

        raw_transformed_data = np.zeros_like(raw_data)
        for _i, (clean_band, _enova_band, _sensai_band) in enumerate(band_results):
            raw_transformed_data += clean_band

        enova_ep = None
        if need_orig:
            noise_data = orig_data - raw_transformed_data
            ep_samples = max(1, round(sfreq * 1.0))
            enova_ep = compute_enova_per_epoch(
                raw_transformed_data, noise_data, ep_samples
            )
            if compute_metrics:
                enova_ch = compute_enova_per_channel(
                    raw_transformed_data, noise_data, ep_samples
                )
                sensai_val = compute_composite_sensai(
                    raw_transformed_data,
                    noise_data,
                    sfreq,
                    self._reference_cov.data,
                    n_pc=min(3, orig_data.shape[0]),
                )
                self.metrics_ = {
                    "enova_per_epoch": enova_ep,
                    "enova_per_channel": enova_ch,
                    "mean_enova": (
                        float(np.mean(enova_ep)) if len(enova_ep) > 0 else 0.0
                    ),
                    "sensai_score": sensai_val,
                }

        raw_transform._data = raw_transformed_data

        if bad_ep_thresh is not None and enova_ep is not None:
            self.bad_epochs_ = np.asarray(enova_ep > bad_ep_thresh, dtype=bool)
            ann = annotate_bad_epochs(
                raw_transform,
                enova_ep,
                epoch_duration=ep_samples / sfreq,
                threshold=bad_ep_thresh,
            )
            if len(ann) > 0:
                _append_raw_annotations(raw_transform, ann)

        if interpolate_bads and self.bad_channels_:
            return _interpolate_bad_channels(
                raw,
                raw_transform,
                self.bad_channels_,
                reference=self._reference,
                reference_cov=self._reference_cov_arg,
            )
        return raw_transform

    def _transform_wavelet_band(
        self,
        wavelet_fit,
        raw_data,
        sfreq,
        actual_level,
        is_same_raw=False,
        engine=None,
        compute_metrics=True,
    ):
        """Transform a single adaptive wavelet band."""
        current_engine = ensure_engine(engine) if engine is not None else self.engine
        band_idx = wavelet_fit["band_index"]
        ignore = wavelet_fit["ignore"]

        if ignore:
            return np.zeros_like(raw_data), 0.0, 0.0

        if is_same_raw and wavelet_fit.get("band_data") is not None:
            band_data = wavelet_fit["band_data"]
        else:
            band_data = _modwt_haar_single_band(
                raw_data.T, actual_level, band_idx, engine=current_engine
            )

        epoch_duration = wavelet_fit["duration"]
        thresh1, thresh2 = wavelet_fit["model"]._get_transform_thresholds(
            raw_data.shape[1], sfreq, epoch_duration
        )

        band_ref_cov = (
            wavelet_fit["model"]._reference_cov.data
            if wavelet_fit["model"] is not None
            else self._reference_cov.data
        )
        wf_model = wavelet_fit["model"]
        sig_type = (
            wf_model._signal_type if wf_model is not None else None
        ) or _detect_signal_type(self._info)
        enable_shield = getattr(self, "spatial_shield", True) and (
            sig_type in ("eeg", "meg")
        )
        band_dipole_shield = (
            getattr(wf_model, "_dipole_shield", None)
            if wf_model is not None
            else getattr(self, "_dipole_shield", None)
        )
        clean_band, noise_band = _clean_continuous_dual_stream(
            band_data,
            sfreq=sfreq,
            reference_cov=band_ref_cov,
            epoch_duration=epoch_duration,
            threshold=thresh1,
            threshold_stream2=thresh2,
            engine=current_engine,
            spatial_shield=enable_shield,
            signal_type=sig_type,
            dipole_shield=band_dipole_shield,
        )
        if not compute_metrics:
            return clean_band, 0.0, 0.0
        ep_samples_band = max(1, round(sfreq * 1.0))
        enova_band = float(
            np.mean(compute_enova_per_epoch(clean_band, noise_band, ep_samples_band))
        )
        runs = wavelet_fit["model"]._fit.get("sensai_runs", [])
        sensai_band = max(r[1] for r in runs) if len(runs) > 0 else 0.0
        return clean_band, enova_band, sensai_band

    def clear_cache(self):
        """Clear cached intermediate representations to free memory.

        Returns
        -------
        self : AdaptiveMultibandGedai
            The instance itself.
        """
        self._fitted_raw_id = None
        self._fitted_raw_shape = None
        self._fitted_raw_ch_names = None
        self._fitted_raw_bads = None
        self._cached_broadband_data = None
        self._cached_prefiltered_data = None
        if self._wavelets_fits is not None:
            for wf in self._wavelets_fits:
                if "band_data" in wf:
                    wf["band_data"] = None
        return self

    def plot_fit(self):
        """Plot the fitting results.

        Returns
        -------
        figs : list of matplotlib.figure.Figure
            A list of figures showing the fitting results for each wavelet band.
        """
        self._check_fit()
        wavelet_fits = self._wavelets_fits
        figs = []
        for w, wavelet_fit in enumerate(wavelet_fits):
            if not wavelet_fit["ignore"]:
                fig = wavelet_fit["model"].plot_fit()[0]
                fig.suptitle(
                    f"Band {w + 1}: {wavelet_fit['fmin']:.2f}-"
                    f"{wavelet_fit['fmax']:.2f} Hz"
                )
                figs.append(fig)
        return figs

    @property
    def ch_names(self):
        """Get the channel names used during fitting.

        Returns
        -------
        ch_names : list of str
            The channel names that were used during model fitting.
        """
        self._check_fit()
        return self._reference_cov.ch_names

    @property
    def summary(self) -> str:
        """Formatted ASCII summary table of the model fitting metrics.

        Returns
        -------
        summary_str : str
            Formatted ASCII summary table.
        """
        self._check_fit()
        table_str = _format_summary_table(self)
        return table_str

    def fit_summary(self) -> str:
        """Compatibility wrapper for the fitted-model summary.

        Returns
        -------
        summary_str : str
            Formatted ASCII summary table.
        """
        return self.summary

    def plot_sensai(
        self,
        raw_before: BaseRaw,
        raw_after: BaseRaw | None = None,
        epoch_duration_sec: float = 1.0,
        n_pc: int = 3,
        show: bool = True,
    ):
        """Plot SENSAI subspace similarity and manifold classification.

        Replicates MATLAB's SENSAI_visualization.m with side-by-side
        Before/After subspace projections, LDA decision boundary shading,
        marginal KDE distributions, ENOVA-weighted Welch PSD, and per-channel
        ENOVA topoplot.

        Parameters
        ----------
        raw_before : mne.io.BaseRaw
            Original EEG recording before denoising.
        raw_after : mne.io.BaseRaw | None
            Cleaned EEG recording after denoising. If None, automatically computed.
        epoch_duration_sec : float
            Epoch duration in seconds (default 1.0s).
        n_pc : int
            Number of principal components for SSI calculation (default 3 for EEG).
        show : bool
            Whether to call plt.show() or return the figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The SENSAI visualization figure.
        metrics : dict
            A dictionary containing the computed SENSAI and ENOVA metrics.
        """
        from ..viz.sensai_viz import plot_sensai_visualization

        self._check_fit()
        auto_transformed = raw_after is None
        if auto_transformed:
            raw_after = self.transform_raw(raw_before, verbose=False)

        ch_names = list(self.ch_names)
        raw_before_eval = raw_before.copy().pick(ch_names).reorder_channels(ch_names)
        if getattr(self, "_ref_spec", None) is not None:
            _apply_eeg_reference(raw_before_eval, self._ref_spec)
        raw_after_eval = raw_after.copy().pick(ch_names).reorder_channels(ch_names)

        score = (
            self.metrics_.get("sensai_score")
            if auto_transformed and self.metrics_
            else (self.fit_metrics_.get("sensai_score") if self.fit_metrics_ else None)
        )
        mean_enova = (
            self.metrics_.get("mean_enova")
            if auto_transformed and self.metrics_
            else None
        )
        enova_per_ch = (
            self.metrics_.get("enova_per_channel")
            if auto_transformed and self.metrics_
            else None
        )
        if enova_per_ch is not None and len(enova_per_ch) != len(ch_names):
            enova_per_ch = None

        return plot_sensai_visualization(
            raw_before=raw_before_eval,
            raw_after=raw_after_eval,
            reference_cov=self._reference_cov,
            epoch_duration_sec=epoch_duration_sec,
            n_pc=n_pc,
            sensai_score=score,
            mean_enova=mean_enova,
            enova_per_channel=enova_per_ch,
            title_suffix=f"{self.__class__.__name__}",
            show=show,
        )

    def __repr__(self) -> str:
        """Return a compact representation of the model status."""
        status = "fitted" if self.fitted else "unfitted"
        metrics_info = ""
        if getattr(self, "metrics_", None) is not None:
            sensai = self.metrics_.get("sensai_score", 0.0)
            enova = self.metrics_.get("mean_enova", 0.0) * 100
            metrics_info = f", SENSAI={sensai:.2f}%, Mean ENOVA={enova:.2f}%"
        return f"<{self.__class__.__name__} ({status}{metrics_info})>"
