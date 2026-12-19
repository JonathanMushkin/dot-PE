"""
Conditional sampling from IntrinsicIASPrior.

`ConditionalPriorSampler` draws the sampled parameters of cogwheel's IntrinsicIASPrior
that a Zoomer Gaussian does not cover, uniformly over their prior ranges, given values
of the ones it does cover (the Zoomer coordinates, `zoom_params`; default mchirp, lnq,
chieff).

Zoomer coordinates
------------------
Any non-empty subset of the prior's sampled parameters, each at most once, where:

- a periodic parameter of the prior (`periodic_params`: phi_jl_hat, phi12) enters the
  Gaussian as its offset from a centre angle (`angle_offsets`), wrapped to
  [-period/2, period/2). The map from offset to angle is a rotation of the circle
  (Jacobian 1), so the proposal density of the angle is that of the offset.
  `fit_zoomer` sets the centre angle to the weighted circular mean of the fit samples,
  so that the Gaussian's cut is opposite the posterior;
- a folded-reflected parameter of the prior (`folded_reflected_params`: costheta_jn) may
  enter as ``"abs_" + name``: the Gaussian covers |costheta_jn| and the sign is drawn
  + or - with probability 1/2 (proposal density halved);
- in aligned-spin mode, only mchirp, lnq, chieff, cumchidiff and costheta_jn are
  sampled.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import qmc

from cogwheel.gw_prior import IntrinsicIASPrior
from cogwheel.gw_prior.mass import UniformDetectorFrameMassesPrior

# ── Zoomer coordinates ─────────────────────────────────────────────────────────

DEFAULT_ZOOM_PARAMS = ("mchirp", "lnq", "chieff")
FOLD_PREFIX = "abs_"
PERIODIC_PARAMS = tuple(IntrinsicIASPrior.periodic_params)
FOLDED_PARAMS = tuple(IntrinsicIASPrior.folded_reflected_params)
# Coordinates a Zoomer Gaussian may cover: every IntrinsicIASPrior sampled parameter and
# the folded form of each folded-reflected one.
ZOOM_COORDINATES = tuple(IntrinsicIASPrior.sampled_params) + tuple(
    FOLD_PREFIX + p for p in FOLDED_PARAMS
)
# Sampled parameters drawn in aligned-spin mode (the others are set to zero).
ALIGNED_SPIN_PARAMS = ("mchirp", "lnq", "chieff", "cumchidiff", "costheta_jn")


def sampled_name(coordinate: str) -> str:
    """
    The IntrinsicIASPrior sampled parameter a Zoomer coordinate sets.

    Parameters
    ----------
    coordinate
        A name of `ZOOM_COORDINATES`.

    Returns
    -------
    str
        ``"costheta_jn"`` for ``"abs_costheta_jn"``, else `coordinate` itself.
    """
    if (
        coordinate.startswith(FOLD_PREFIX)
        and coordinate[len(FOLD_PREFIX) :] in FOLDED_PARAMS
    ):
        return coordinate[len(FOLD_PREFIX) :]
    return coordinate


def is_folded(coordinate: str) -> bool:
    """
    Whether a Zoomer coordinate is the folded form of a sampled parameter.

    Parameters
    ----------
    coordinate
        A name of `ZOOM_COORDINATES`.

    Returns
    -------
    bool
        True for ``"abs_" + name`` with `name` a folded-reflected parameter.
    """
    return sampled_name(coordinate) != coordinate


def validate_zoom_params(
    zoom_params: Sequence[str], aligned_spin: bool = False
) -> tuple[str, ...]:
    """
    Check a list of Zoomer coordinates.

    Parameters
    ----------
    zoom_params
        Names of `ZOOM_COORDINATES`: non-empty, each sampled parameter at most once and,
        in aligned-spin mode, only parameters of `ALIGNED_SPIN_PARAMS`.
    aligned_spin
        Whether the samples are aligned-spin.

    Returns
    -------
    tuple of str
        `zoom_params` as a tuple.

    Raises
    ------
    TypeError
        If `zoom_params` is a string.
    ValueError
        If the list breaks one of the rules above.
    """
    if isinstance(zoom_params, str):
        raise TypeError(
            "zoom_params must be a sequence of coordinate names, not a string."
        )
    params = tuple(zoom_params)
    if not params:
        raise ValueError("At least one Zoomer coordinate is required.")
    unknown = [p for p in params if p not in ZOOM_COORDINATES]
    if unknown:
        raise ValueError(
            f"Unsupported Zoomer coordinates {unknown}; supported: {ZOOM_COORDINATES}."
        )
    names = [sampled_name(p) for p in params]
    if len(set(names)) != len(names):
        raise ValueError(f"Zoomer coordinates set a sampled parameter twice: {params}.")
    if aligned_spin:
        not_drawn = [p for p in names if p not in ALIGNED_SPIN_PARAMS]
        if not_drawn:
            raise ValueError(
                f"{not_drawn} are not sampled in aligned-spin mode "
                f"(sampled: {ALIGNED_SPIN_PARAMS})."
            )
    return params


def circular_mean(
    angles: np.ndarray, weights: np.ndarray, lo: float, hi: float
) -> float:
    """
    Weighted circular mean of angles.

    Parameters
    ----------
    angles
        Angles in [lo, hi), period hi - lo.
    weights
        Non-negative weights, one per angle.
    lo, hi
        Range of the angles.

    Returns
    -------
    float
        The angle of the weighted mean of the unit vectors, in [lo, hi).
    """
    period = hi - lo
    phase = 2 * np.pi * (np.asarray(angles, dtype=float) - lo) / period
    w = np.asarray(weights, dtype=float)
    mean_phase = np.arctan2(np.sum(w * np.sin(phase)), np.sum(w * np.cos(phase)))
    return float(lo + (mean_phase % (2 * np.pi)) * period / (2 * np.pi))


class ConditionalPriorSampler:
    """
    Sample from IntrinsicIASPrior conditioned on the Zoomer coordinates.

    The sampled parameters the Zoomer coordinates (`zoom_params`) do not set are drawn
    uniformly over their prior ranges; see the module docstring for the coordinates.

    Parameters
    ----------
    mchirp_range : tuple[float, float]
        Range of detector-frame chirp masses (M_sun).
    q_min : float
        Minimum mass ratio m2/m1.
    f_ref : float
        Reference frequency (Hz).
    q_max : float, optional
        Maximum mass ratio m2/m1 (default 1).
    aligned_spin : bool, optional
        If True, in-plane spins are zero and only `ALIGNED_SPIN_PARAMS` are sampled.
        Default is False (precessing mode).
    seed : int, optional
        Seed of the uniform draws. The random engine is re-created from it on every
        call, so repeated calls with the same inputs return the same draws.
    zoom_params : sequence of str, optional
        The Zoomer coordinates (`ZOOM_COORDINATES`). Default (mchirp, lnq, chieff).
    angle_offsets : dict, optional
        Centre angle of each periodic Zoomer coordinate (set by `fit_zoomer`).
    """

    def __init__(
        self,
        mchirp_range: tuple[float, float],
        q_min: float,
        f_ref: float,
        q_max: float = 1.0,
        aligned_spin: bool = False,
        seed: Optional[int] = None,
        zoom_params: Sequence[str] = DEFAULT_ZOOM_PARAMS,
        angle_offsets: Optional[Dict[str, float]] = None,
    ):
        self.mchirp_range = mchirp_range
        self.q_min = q_min
        self.q_max = q_max
        self.f_ref = f_ref
        self.aligned_spin = aligned_spin
        self.seed = seed
        self.zoom_params = validate_zoom_params(zoom_params, aligned_spin)
        self.angle_offsets = {k: float(v) for k, v in (angle_offsets or {}).items()}
        unused = set(self.angle_offsets) - set(self.periodic_zoom_params)
        if unused:
            raise ValueError(
                f"angle_offsets for non-periodic Zoomer coordinates: {unused}."
            )

        self.prior = IntrinsicIASPrior(
            mchirp_range=mchirp_range,
            q_min=q_min,
            f_ref=f_ref,
        )

        self._identify_parameter_mapping()
        for coordinate in self.zoom_params:
            if is_folded(coordinate):
                lo, hi = self.param_range(sampled_name(coordinate))
                if not np.isclose(lo, -hi):
                    raise ValueError(
                        f"{coordinate} needs a range symmetric about 0, got {(lo, hi)}."
                    )

    def _identify_parameter_mapping(self):
        """Identify which subpriors correspond to which standard_params."""
        self.mass_prior = None
        self.aligned_spin_prior = None
        self.inplane_spin_prior = None

        for subprior in self.prior.subpriors:
            if isinstance(subprior, UniformDetectorFrameMassesPrior):
                self.mass_prior = subprior
            elif hasattr(subprior, "standard_params"):
                if (
                    "s1z" in subprior.standard_params
                    and "s2z" in subprior.standard_params
                ):
                    if "chieff" in getattr(subprior, "range_dic", {}):
                        self.aligned_spin_prior = subprior
                elif "iota" in subprior.standard_params:
                    self.inplane_spin_prior = subprior

        if self.mass_prior is None or self.aligned_spin_prior is None:
            raise RuntimeError("Could not identify mass_prior and aligned_spin_prior.")
        if self.inplane_spin_prior is None:
            raise RuntimeError("Could not identify inplane_spin_prior.")

    @property
    def periodic_zoom_params(self) -> list[str]:
        """The Zoomer coordinates that are periodic parameters of the prior."""
        return [p for p in self.zoom_params if p in PERIODIC_PARAMS]

    @property
    def remaining_sampled_params(self) -> list[str]:
        """
        Parameters drawn uniformly over their prior range: the sampled parameters not
        set by the Zoomer coordinates (`zoom_params`).

        The order fixes which column of the uniform draws each parameter takes. mchirp,
        lnq and chieff come last, so the other parameters keep the columns they have
        with the default coordinates.
        """
        if self.aligned_spin:
            candidates = ["costheta_jn", "cumchidiff"]
        else:
            candidates = [
                "cumchidiff",
                "costheta_jn",
                "phi_jl_hat",
                "phi12",
                "cums1r_s1z",
                "cums2r_s2z",
            ]
        candidates += list(DEFAULT_ZOOM_PARAMS)
        fixed = {sampled_name(p) for p in self.zoom_params}
        return [p for p in candidates if p not in fixed]

    def param_range(self, name: str) -> tuple[float, float]:
        """
        Prior range of a sampled parameter.

        Parameters
        ----------
        name
            A sampled parameter of IntrinsicIASPrior.

        Returns
        -------
        tuple of float
            (lower, upper); for lnq, (ln q_min, ln q_max).
        """
        if name == "mchirp":
            return (float(self.mchirp_range[0]), float(self.mchirp_range[1]))
        if name == "lnq":
            return (float(np.log(self.q_min)), float(np.log(self.q_max)))
        prior = (
            self.aligned_spin_prior
            if name in ("chieff", "cumchidiff")
            else self.inplane_spin_prior
        )
        return tuple(float(x) for x in prior.range_dic[name])

    def coordinate_range(self, coordinate: str) -> tuple[float, float]:
        """
        Bounds of a Zoomer coordinate.

        Parameters
        ----------
        coordinate
            A name of `zoom_params`.

        Returns
        -------
        tuple of float
            The prior range of its sampled parameter; [0, max |range|] for a folded
            coordinate; [-period/2, period/2] for a periodic one (an offset from its
            centre angle).
        """
        lo, hi = self.param_range(sampled_name(coordinate))
        if is_folded(coordinate):
            return (0.0, float(max(abs(lo), abs(hi))))
        if coordinate in PERIODIC_PARAMS:
            return (-(hi - lo) / 2, (hi - lo) / 2)
        return (lo, hi)

    def coordinate_bounds(self) -> dict:
        """
        Bounds of all Zoomer coordinates.

        Returns
        -------
        dict
            ``{index: (lower, upper)}`` per `zoom_params` entry, as `Zoomer.sample`
            takes them.
        """
        return {i: self.coordinate_range(p) for i, p in enumerate(self.zoom_params)}

    def _angle_offset(self, coordinate: str) -> float:
        if coordinate not in self.angle_offsets:
            raise ValueError(
                f"No angle offset for the periodic Zoomer coordinate {coordinate}; "
                "set angle_offsets (fit_zoomer does)."
            )
        return self.angle_offsets[coordinate]

    def coordinates_from_samples(self, df: pd.DataFrame) -> np.ndarray:
        """
        Zoomer coordinates of samples.

        Parameters
        ----------
        df
            Samples with a column for the sampled parameter of each Zoomer coordinate.

        Returns
        -------
        np.ndarray
            Shape (n_samples, len(zoom_params)): |costheta_jn| for a folded coordinate,
            the offset from the centre angle for a periodic one.
        """
        columns = []
        for p in self.zoom_params:
            x = df[sampled_name(p)].to_numpy(float)
            if is_folded(p):
                x = np.abs(x)
            elif p in PERIODIC_PARAMS:
                lo, hi = self.param_range(p)
                period = hi - lo
                x = (x - self._angle_offset(p) + period / 2) % period - period / 2
            columns.append(x)
        return np.column_stack(columns)

    def samples_from_coordinates(
        self, coordinates: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> tuple[Dict[str, np.ndarray], float]:
        """
        Sampled-parameter values of Zoomer coordinates (inverse of
        `coordinates_from_samples`).

        Parameters
        ----------
        coordinates
            Shape (n_samples, len(zoom_params)).
        rng
            Generator of the random signs of folded coordinates (+ or - with probability
            1/2). None: a fresh, unseeded one.

        Returns
        -------
        fixed : dict
            Arrays keyed by sampled parameter, as `sample_given` takes them.
        log_factor : float
            Log of the factor this map adds to the proposal density: log 1/2 per folded
            coordinate.
        """
        coordinates = np.atleast_2d(np.asarray(coordinates, dtype=float))
        fixed = {}
        log_factor = 0.0
        for j, p in enumerate(self.zoom_params):
            x = coordinates[:, j]
            if is_folded(p):
                rng = rng if rng is not None else np.random.default_rng()
                x = rng.choice([-1.0, 1.0], size=len(x)) * x
                log_factor += np.log(0.5)
            elif p in PERIODIC_PARAMS:
                lo, hi = self.param_range(p)
                x = lo + (self._angle_offset(p) - lo + x) % (hi - lo)
            fixed[sampled_name(p)] = x
        return fixed, log_factor

    def _uniform_draws(self, n_samples: int, method: str) -> np.ndarray:
        """Uniform [0, 1) draws, shape (len(remaining_sampled_params), n_samples)."""
        n_dims = len(self.remaining_sampled_params)
        if method == "qmc":
            sampler = qmc.Halton(d=n_dims, scramble=True, seed=self.seed)
            return sampler.random(n_samples).T
        rng = np.random.default_rng(self.seed)
        return rng.random((n_dims, n_samples))

    def _draw(
        self, fixed: Dict[str, np.ndarray], method: str
    ) -> list[tuple[dict, dict]]:
        """(standard, sampled) parameter dicts, one pair per row of `fixed`."""
        expected = {sampled_name(p) for p in self.zoom_params}
        if set(fixed) != expected:
            raise ValueError(
                f"fixed must hold exactly {sorted(expected)} (zoom_params "
                f"{self.zoom_params}); got {sorted(fixed)}."
            )
        fixed = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in fixed.items()}
        n_samples = len(next(iter(fixed.values())))
        if any(len(v) != n_samples for v in fixed.values()):
            raise ValueError("All input arrays must have the same length")

        remaining_sampled_params = self.remaining_sampled_params
        u = self._uniform_draws(n_samples, method)

        rows = []
        for i in range(n_samples):
            sampled_params = {k: v[i] for k, v in fixed.items()}
            for j, param_name in enumerate(remaining_sampled_params):
                param_range = self.param_range(param_name)
                sampled_params[param_name] = param_range[0] + u[j, i] * (
                    param_range[1] - param_range[0]
                )

            if self.aligned_spin:
                sampled_params["phi_jl_hat"] = 0.0
                sampled_params["phi12"] = 0.0
                sampled_params["cums1r_s1z"] = 0.0
                sampled_params["cums2r_s2z"] = 0.0

            standard_params = self.prior.transform(
                **sampled_params,
                f_ref=self.f_ref,
            )

            if self.aligned_spin:
                standard_params["s1x_n"] = 0.0
                standard_params["s1y_n"] = 0.0
                standard_params["s2x_n"] = 0.0
                standard_params["s2y_n"] = 0.0

            rows.append((standard_params, sampled_params))
        return rows

    def sample(
        self,
        n_samples: int,
        mchirp: Optional[float] = None,
        lnq: Optional[float] = None,
        chieff: Optional[float] = None,
        method: str = "qmc",
        **fixed: float,
    ) -> pd.DataFrame:
        """
        Draw `n_samples` samples at one fixed value of each Zoomer coordinate.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        mchirp, lnq, chieff : float, optional
            Fixed values, required when they are Zoomer coordinates.
        method : str, optional
            Sampling method: "qmc" (quasi-Monte Carlo) or "mc" (Monte Carlo).
            Default is "qmc".
        **fixed : float
            Fixed values of the other Zoomer coordinates, keyed by sampled parameter
            (signed costheta_jn for abs_costheta_jn; for a periodic coordinate, the
            angle itself).

        Returns
        -------
        pd.DataFrame
            Standard parameters, one row per sample.
        """
        given = {"mchirp": mchirp, "lnq": lnq, "chieff": chieff, **fixed}
        given = {
            k: np.full(n_samples, v, dtype=float)
            for k, v in given.items()
            if v is not None
        }
        return pd.DataFrame([standard for standard, _ in self._draw(given, method)])

    def sample_array(
        self,
        n_samples: int,
        mchirp: Optional[float] = None,
        lnq: Optional[float] = None,
        chieff: Optional[float] = None,
        method: str = "qmc",
        **fixed: float,
    ) -> Dict[str, np.ndarray]:
        """`sample`, returned as a dict of arrays keyed by standard parameter."""
        df = self.sample(n_samples, mchirp, lnq, chieff, method, **fixed)
        return {col: df[col].values for col in df.columns}

    def sample_vectorized(
        self,
        mchirp: np.ndarray,
        lnq: np.ndarray,
        chieff: np.ndarray,
        method: str = "mc",
    ) -> pd.DataFrame:
        """
        One sample per row of (mchirp, lnq, chieff), for the default Zoomer coordinates;
        see `sample_given` for any coordinates.

        Returns
        -------
        pd.DataFrame
            Standard parameters (m1, m2, s1z, s2z, iota, s1x_n, ...) and sampled
            parameters (mchirp, lnq, chieff, cumchidiff, costheta_jn, phi_jl_hat, phi12,
            cums1r_s1z, cums2r_s2z), one row per input row.
        """
        n_samples = len(mchirp)
        if len(lnq) != n_samples or len(chieff) != n_samples:
            raise ValueError("All input arrays must have the same length")
        return self.sample_given(
            {"mchirp": mchirp, "lnq": lnq, "chieff": chieff}, method=method
        )

    def sample_given(
        self, fixed: Dict[str, np.ndarray], method: str = "mc"
    ) -> pd.DataFrame:
        """
        One sample per row of fixed values: the sampled parameters set by the Zoomer
        coordinates are given, the others (`remaining_sampled_params`) are drawn
        uniformly.

        Parameters
        ----------
        fixed : dict
            Arrays of equal length keyed by sampled parameter, one for each Zoomer
            coordinate (`sampled_name`): the signed costheta_jn for abs_costheta_jn, the
            angle itself for a periodic coordinate.
        method : str, optional
            Sampling method: "qmc" or "mc". Default is "mc".

        Returns
        -------
        pd.DataFrame
            Standard and sampled parameters, one row per input row.
        """
        return pd.DataFrame(
            [{**standard, **sampled} for standard, sampled in self._draw(fixed, method)]
        )

    def to_json(self, path: Union[str, Path]) -> None:
        """Save ConditionalPriorSampler state to JSON file.

        Parameters
        ----------
        path : str or Path
            Path to JSON file to save.
        """
        path = Path(path)
        data = {
            "mchirp_range": list(self.mchirp_range),
            "q_min": self.q_min,
            "q_max": self.q_max,
            "f_ref": self.f_ref,
            "aligned_spin": self.aligned_spin,
            "seed": self.seed,
            "zoom_params": list(self.zoom_params),
            "angle_offsets": self.angle_offsets,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ConditionalPriorSampler":
        """Load ConditionalPriorSampler state from JSON file (files without
        `zoom_params` load with the default coordinates).

        Parameters
        ----------
        path : str or Path
            Path to JSON file to load.

        Returns
        -------
        ConditionalPriorSampler
            Reconstructed ConditionalPriorSampler instance.
        """
        from cogwheel.utils import read_json

        path = Path(path)
        data = read_json(path)

        return cls(
            mchirp_range=tuple(data["mchirp_range"]),
            q_min=data["q_min"],
            f_ref=data["f_ref"],
            q_max=data.get("q_max", 1.0),
            aligned_spin=data.get("aligned_spin", False),
            seed=data.get("seed"),
            zoom_params=tuple(data.get("zoom_params", DEFAULT_ZOOM_PARAMS)),
            angle_offsets=data.get("angle_offsets"),
        )


# ── Examples ──
#
# from dot_pe.zoom import ConditionalPriorSampler
#
# sampler = ConditionalPriorSampler(mchirp_range=(10, 20), q_min=0.3, f_ref=50, seed=42)
#
# # 1000 samples at fixed mchirp, lnq, chieff (default coordinates); the other sampled
# # parameters are uniform over their prior ranges. Standard parameters are returned.
# samples = sampler.sample(1000, mchirp=15.0, lnq=-0.2, chieff=0.1, method="qmc")
#
# # One sample per row of given values, with any Zoomer coordinates:
# sampler = ConditionalPriorSampler(
#     mchirp_range=(10, 20), q_min=0.3, f_ref=50, seed=42,
#     zoom_params=("mchirp", "lnq", "chieff", "abs_costheta_jn"),
# )
# df = sampler.sample_given(
#     {"mchirp": [15.0, 16.0], "lnq": [-0.2, -0.1], "chieff": [0.1, 0.0],
#      "costheta_jn": [0.9, -0.8]}
# )
