"""
Conditional sampling from IntrinsicIASPrior.

This module provides functionality to sample from IntrinsicIASPrior
conditioned on fixed values of f_ref and of the Zoomer coordinates (default mchirp, lnq,
chieff; see `ZOOM_COORDINATES`).
"""

import json
from pathlib import Path
from typing import Optional, Dict, Union

import numpy as np
import pandas as pd
from scipy.stats import qmc

from cogwheel.gw_prior import IntrinsicIASPrior
from cogwheel.gw_prior.mass import UniformDetectorFrameMassesPrior

# ── Zoomer coordinates ──

DEFAULT_ZOOM_PARAMS = ("mchirp", "lnq", "chieff")
# Coordinates a Zoomer Gaussian may cover. All are IntrinsicIASPrior sampled parameters
# except "abs_costheta_jn": |costheta_jn|, folded (a random sign is drawn afterwards).
# phi_jl_hat and phi12 are periodic and are not supported.
ZOOM_COORDINATES = (
    "mchirp", "lnq", "chieff", "cumchidiff", "cums1r_s1z", "cums2r_s2z",
    "costheta_jn", "abs_costheta_jn",
)  # fmt: skip
INPLANE_COORDINATES = ("cums1r_s1z", "cums2r_s2z")


def sampled_name(coordinate: str) -> str:
    """The IntrinsicIASPrior sampled parameter a Zoomer coordinate sets."""
    return "costheta_jn" if coordinate == "abs_costheta_jn" else coordinate


def validate_zoom_params(zoom_params, aligned_spin: bool = False) -> tuple[str, ...]:
    """Check a list of Zoomer coordinates and return it as a tuple.

    It must contain mchirp, lnq and chieff, only names of `ZOOM_COORDINATES`, each
    sampled parameter at most once, and no in-plane spin coordinate in aligned-spin mode.
    """
    params = tuple(zoom_params)
    unknown = [p for p in params if p not in ZOOM_COORDINATES]
    if unknown:
        raise ValueError(
            f"Unsupported Zoomer coordinates {unknown}; supported: {ZOOM_COORDINATES} "
            "(phi_jl_hat and phi12 are periodic and not supported)."
        )
    missing = [p for p in DEFAULT_ZOOM_PARAMS if p not in params]
    if missing:
        raise ValueError(f"Zoomer coordinates must include {missing}.")
    names = [sampled_name(p) for p in params]
    if len(set(names)) != len(names):
        raise ValueError(f"Zoomer coordinates set a sampled parameter twice: {params}.")
    if aligned_spin and any(p in INPLANE_COORDINATES for p in params):
        raise ValueError("In-plane spin coordinates are not sampled in aligned-spin mode.")
    return params


class ConditionalPriorSampler:
    """
    Sample from IntrinsicIASPrior conditioned on fixed parameters.

    This class allows sampling the remaining parameters (cumchidiff, in-plane spins and
    orientation) when f_ref, mchirp, lnq, chieff are fixed.

    Parameters
    ----------
    mchirp_range : tuple[float, float]
        Range of chirp masses (M_sun).
    q_min : float
        Minimum mass ratio.
    f_ref : float
        Reference frequency (Hz).
    aligned_spin : bool, optional
        If True, only sample costheta_jn (iota) and zero out in-plane spins.
        Default is False (precessing mode).
    seed : int, optional
        Random seed for reproducibility.
    zoom_params : sequence of str, optional
        The coordinates fixed by the Zoomer Gaussian (`ZOOM_COORDINATES`); the other
        sampled parameters are drawn uniformly. Default (mchirp, lnq, chieff).
    """

    def __init__(
        self,
        mchirp_range: tuple[float, float],
        q_min: float,
        f_ref: float,
        q_max: float = 1.0,
        aligned_spin: bool = False,
        seed: Optional[int] = None,
        zoom_params=DEFAULT_ZOOM_PARAMS,
    ):
        self.mchirp_range = mchirp_range
        self.q_min = q_min
        self.q_max = q_max
        self.f_ref = f_ref
        self.aligned_spin = aligned_spin
        self.seed = seed
        self.zoom_params = validate_zoom_params(zoom_params, aligned_spin)

        self.prior = IntrinsicIASPrior(
            mchirp_range=mchirp_range,
            q_min=q_min,
            f_ref=f_ref,
        )

        self._identify_parameter_mapping()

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
    def remaining_sampled_params(self) -> list[str]:
        """Parameters drawn uniformly over their prior range: the sampled parameters not
        set by the Zoomer coordinates (`zoom_params`).

        The order fixes which column of the uniform draws each parameter takes.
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
        fixed = {sampled_name(p) for p in self.zoom_params}
        return [p for p in candidates if p not in fixed]

    def param_range(self, name: str) -> tuple[float, float]:
        """Prior range of a sampled parameter."""
        if name in ("mchirp", "lnq"):
            return tuple(self.coordinate_range(name))
        prior = (
            self.aligned_spin_prior
            if name in ("chieff", "cumchidiff")
            else self.inplane_spin_prior
        )
        return tuple(float(x) for x in prior.range_dic[name])

    def coordinate_range(self, coordinate: str) -> tuple[float, float]:
        """Bounds of a Zoomer coordinate: its prior range (with `q_max`) or, for
        abs_costheta_jn, [0, max |costheta_jn|]."""
        if coordinate == "mchirp":
            return (float(self.mchirp_range[0]), float(self.mchirp_range[1]))
        if coordinate == "lnq":
            return (float(np.log(self.q_min)), float(np.log(self.q_max)))
        if coordinate == "abs_costheta_jn":
            lo, hi = self.param_range("costheta_jn")
            return (0.0, float(max(abs(lo), abs(hi))))
        return self.param_range(coordinate)

    def _get_fixed_sampled_params(
        self, mchirp: float, lnq: float, chieff: float
    ) -> Dict[str, float]:
        """
        Convert fixed well-measured parameters to sampled_params.

        Parameters
        ----------
        mchirp : float
            Chirp mass (M_sun).
        lnq : float
            Log mass ratio.
        chieff : float
            Effective aligned spin.

        Returns
        -------
        dict
            Dictionary with fixed sampled_params values (mchirp, lnq, chieff).
        """
        return {
            "mchirp": mchirp,
            "lnq": lnq,
            "chieff": chieff,
        }

    def sample(
        self,
        n_samples: int,
        mchirp: float,
        lnq: float,
        chieff: float,
        method: str = "qmc",
    ) -> pd.DataFrame:
        """
        Sample remaining parameters conditioned on fixed well-measured values.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        mchirp : float
            Fixed chirp mass (M_sun).
        lnq : float
            Fixed log mass ratio.
        chieff : float
            Fixed effective aligned spin.
        method : str, optional
            Sampling method: "qmc" (quasi-Monte Carlo) or "mc" (Monte Carlo).
            Default is "qmc".

        Returns
        -------
        pd.DataFrame
            DataFrame with all standard parameters. Fixed parameters (mchirp, lnq,
            chieff, f_ref) are constant across all samples. Sampled parameters
            (cumchidiff, iota, s1x_n, s1y_n, s2x_n, s2y_n) vary.
        """
        if self.zoom_params != DEFAULT_ZOOM_PARAMS:
            raise NotImplementedError(
                "sample() fixes mchirp, lnq, chieff only; use sample_given()."
            )
        fixed_sampled = self._get_fixed_sampled_params(mchirp, lnq, chieff)

        remaining_sampled_params = self.remaining_sampled_params

        if method == "qmc":
            sampler = qmc.Halton(
                d=len(remaining_sampled_params),
                scramble=True,
                seed=self.seed,
            )
            u = sampler.random(n_samples).T
        else:
            rng = np.random.default_rng(self.seed)
            u = rng.random((len(remaining_sampled_params), n_samples))

        samples_list = []
        for i in range(n_samples):
            sampled_params = fixed_sampled.copy()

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

            samples_list.append(standard_params)

        df = pd.DataFrame(samples_list)
        return df

    def sample_array(
        self,
        n_samples: int,
        mchirp: float,
        lnq: float,
        chieff: float,
        method: str = "qmc",
    ) -> Dict[str, np.ndarray]:
        """
        Sample remaining parameters and return as arrays.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        mchirp : float
            Fixed chirp mass (M_sun).
        lnq : float
            Fixed log mass ratio.
        chieff : float
            Fixed effective aligned spin.
        method : str, optional
            Sampling method: "qmc" or "mc". Default is "qmc".

        Returns
        -------
        dict
            Dictionary with parameter names as keys and numpy arrays as values.
        """
        df = self.sample(n_samples, mchirp, lnq, chieff, method)
        return {col: df[col].values for col in df.columns}

    def sample_vectorized(
        self,
        mchirp: np.ndarray,
        lnq: np.ndarray,
        chieff: np.ndarray,
        method: str = "mc",
    ) -> pd.DataFrame:
        """
        Sample one sample for each set of fixed parameters (vectorized).

        Parameters
        ----------
        mchirp : np.ndarray
            Array of fixed chirp masses (M_sun).
        lnq : np.ndarray
            Array of fixed log mass ratios.
        chieff : np.ndarray
            Array of fixed effective aligned spins.
        method : str, optional
            Sampling method: "qmc" or "mc". Default is "mc".

        Returns
        -------
        pd.DataFrame
            DataFrame with all standard parameters and sampled parameters, one row per input parameter set.
            Standard parameters: m1, m2, s1z, s2z, iota, s1x_n, s1y_n, s2x_n, s2y_n, etc.
            Sampled parameters: mchirp, lnq, chieff, cumchidiff, costheta_jn, phi_jl_hat, phi12, cums1r_s1z, cums2r_s2z.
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
        coordinates are given, the others (`remaining_sampled_params`) are drawn uniformly.

        Parameters
        ----------
        fixed : dict
            Arrays of equal length keyed by sampled parameter name, one for each
            Zoomer coordinate (`sampled_name`); for abs_costheta_jn, the signed
            costheta_jn.
        method : str, optional
            Sampling method: "qmc" or "mc". Default is "mc".

        Returns
        -------
        pd.DataFrame
            Standard and sampled parameters, one row per input row.
        """
        expected = {sampled_name(p) for p in self.zoom_params}
        if set(fixed) != expected:
            raise ValueError(
                f"fixed must hold exactly {sorted(expected)} (zoom_params "
                f"{self.zoom_params}); got {sorted(fixed)}."
            )
        fixed = {k: np.asarray(v, dtype=float) for k, v in fixed.items()}
        n_samples = len(fixed["mchirp"])
        if any(len(v) != n_samples for v in fixed.values()):
            raise ValueError("All input arrays must have the same length")

        remaining_sampled_params = self.remaining_sampled_params

        if method == "qmc":
            sampler = qmc.Halton(
                d=len(remaining_sampled_params),
                scramble=True,
                seed=self.seed,
            )
            u = sampler.random(n_samples).T
        else:
            rng = np.random.default_rng(self.seed)
            u = rng.random((len(remaining_sampled_params), n_samples))

        samples_list = []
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

            combined_params = {**standard_params, **sampled_params}
            samples_list.append(combined_params)

        return pd.DataFrame(samples_list)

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
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ConditionalPriorSampler":
        """Load ConditionalPriorSampler state from JSON file.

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
        )


# ============================================================================
# Working Examples
# ============================================================================
#
# Example 1: Basic conditional sampling
# --------------------------------------
# from conditioned_sampling import ConditionalPriorSampler
#
# # Create sampler with prior configuration
# sampler = ConditionalPriorSampler(
#     mchirp_range=(10, 20),
#     q_min=0.3,
#     f_ref=50,
#     seed=42,
# )
#
# # Sample remaining parameters conditioned on fixed values
# # Fixed: m1=15, m2=12, s1z=0.5, s2z=-0.3
# samples = sampler.sample(
#     n_samples=1000,
#     m1=15.0,
#     m2=12.0,
#     s1z=0.5,
#     s2z=-0.3,
#     method="qmc",
# )
#
# # Check that fixed parameters are constant
# print(f"m1 constant: {samples['m1'].nunique() == 1}")
# print(f"m2 constant: {samples['m2'].nunique() == 1}")
# print(f"s1z constant: {samples['s1z'].nunique() == 1}")
# print(f"s2z constant: {samples['s2z'].nunique() == 1}")
# print(f"f_ref constant: {samples['f_ref'].nunique() == 1}")
#
# # Check that sampled parameters vary
# print(f"iota varies: {samples['iota'].nunique() > 1}")
# print(f"s1x_n varies: {samples['s1x_n'].nunique() > 1}")
#
#
# Example 2: Using sample_array for array output
# -----------------------------------------------
# from conditioned_sampling import ConditionalPriorSampler
# import numpy as np
#
# sampler = ConditionalPriorSampler(
#     mchirp_range=(10, 20),
#     q_min=0.3,
#     f_ref=50,
# )
#
# # Get samples as arrays
# samples_dict = sampler.sample_array(
#     n_samples=100,
#     m1=15.0,
#     m2=12.0,
#     s1z=0.5,
#     s2z=-0.3,
# )
#
# # Access individual parameter arrays
# iota_samples = samples_dict["iota"]
# s1x_n_samples = samples_dict["s1x_n"]
# print(f"iota range: [{iota_samples.min():.3f}, {iota_samples.max():.3f}]")
#
#
# Example 3: Monte Carlo sampling
# --------------------------------
# from conditioned_sampling import ConditionalPriorSampler
#
# sampler = ConditionalPriorSampler(
#     mchirp_range=(10, 20),
#     q_min=0.3,
#     f_ref=50,
#     seed=123,
# )
#
# # Use Monte Carlo instead of QMC
# samples = sampler.sample(
#     n_samples=1000,
#     m1=15.0,
#     m2=12.0,
#     s1z=0.5,
#     s2z=-0.3,
#     method="mc",
# )
#
# print(f"Generated {len(samples)} samples")
