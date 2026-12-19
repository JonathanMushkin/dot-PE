#!/usr/bin/env python3
"""Perform a single zoom iteration using previous inference samples.

The script does three core operations:
1. Fit a Gaussian zoomer from previous run, over `--zoom-params` (default mchirp, lnq,
   chieff)
2. Create a new bank using the zoomer + conditional sampler
3. Run inference with the new bank
"""

import argparse
import json
import os
import sys
from pathlib import Path
import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# Add project root to path for CLI execution
if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from cogwheel import data
from cogwheel.gw_prior.spin import UniformEffectiveSpinPrior
from dot_pe import inference, waveform_banks
from dot_pe.mass_prior import get_mass_prior
from dot_pe.zoom.conditional_sampling import (
    DEFAULT_ZOOM_PARAMS,
    ConditionalPriorSampler,
    circular_mean,
    sampled_name,
)
from dot_pe.zoom.zoom import Zoomer
from dot_pe.utils import load_intrinsic_samples_from_rundir


# ============================================================================
# Helper functions
# ============================================================================


def ensure_sampled_columns(
    df: pd.DataFrame, cond_sampler: ConditionalPriorSampler, columns: Sequence[str]
) -> pd.DataFrame:
    """
    Add missing IntrinsicIASPrior sampled parameters to samples.

    Parameters
    ----------
    df
        Samples with standard parameters (m1, m2, s1z, s2z, iota, s1x_n, ...), e.g.
        cogwheel's `samples.feather`. Not modified.
    cond_sampler
        Supplies the prior (its inverse transform) and f_ref.
    columns
        Sampled parameters that must be present.

    Returns
    -------
    pd.DataFrame
        `df` itself if it has all `columns`; otherwise a copy with the missing ones
        computed from the standard parameters.
    """
    missing = [c for c in columns if c not in df]
    if not missing:
        return df
    std = df.reset_index(drop=True).copy()
    for col, value in (("f_ref", cond_sampler.f_ref), ("l1", 0.0), ("l2", 0.0)):
        if col not in std:
            std[col] = value
    cond_sampler.prior.inverse_transform_samples(std)
    out = df.copy()
    for col in missing:
        out[col] = std[col].to_numpy(float)
    return out


def fit_zoomer(
    df: pd.DataFrame,
    weights: np.ndarray,
    prior_kwargs: dict,
    seed: int,
    n_sig: Optional[float] = None,
    aligned_spin: bool = False,
    zoom_params: Sequence[str] = DEFAULT_ZOOM_PARAMS,
    *,
    params: Optional[Sequence[str]] = None,
) -> tuple[Zoomer, ConditionalPriorSampler, dict]:
    """
    Fit a Gaussian zoomer to weighted samples.

    Parameters
    ----------
    df
        Samples with the sampled parameters of the Zoomer coordinates, or with standard
        parameters from which they are computed (`ensure_sampled_columns`).
    weights
        Non-negative weights, one per sample.
    prior_kwargs
        `ConditionalPriorSampler` arguments: mchirp_range, q_min, f_ref, optionally
        q_max.
    seed
        Engine seed of the Zoomer and seed of the conditional sampler.
    n_sig
        Passed to `Zoomer.fit` (None: the weighted covariance as is).
    aligned_spin
        Whether the samples are aligned-spin.
    zoom_params
        Zoomer coordinates: any non-empty subset of
        `conditional_sampling.ZOOM_COORDINATES` (default mchirp, lnq, chieff). A
        periodic coordinate is centred on the weighted circular mean of the samples
        (`ConditionalPriorSampler.angle_offsets`).
    params
        Deprecated name of `zoom_params`.

    Returns
    -------
    zoomer : Zoomer
        The fitted Gaussian, `params` set to the coordinates.
    cond_sampler : ConditionalPriorSampler
        The conditional sampler of the same coordinates.
    bounds : dict
        The coordinates' ranges (`ConditionalPriorSampler.coordinate_bounds`), to draw
        with (`draw_from_zoomer`).

    Raises
    ------
    ValueError
        If a coordinate's weighted standard deviation is below 1e-6 of its range (e.g.
        in-plane spins of samples from an aligned-spin bank).
    """
    if params is not None:
        warnings.warn(
            "fit_zoomer(params=...) is deprecated; use zoom_params.",
            DeprecationWarning,
            stacklevel=2,
        )
        zoom_params = params
    cond_sampler = ConditionalPriorSampler(
        **prior_kwargs, aligned_spin=aligned_spin, seed=seed, zoom_params=zoom_params
    )
    coords = cond_sampler.zoom_params
    df = ensure_sampled_columns(df, cond_sampler, [sampled_name(p) for p in coords])
    weights = np.asarray(weights, dtype=float)
    cond_sampler.angle_offsets = {
        p: circular_mean(df[p].to_numpy(float), weights, *cond_sampler.param_range(p))
        for p in cond_sampler.periodic_zoom_params
    }
    coordinates = cond_sampler.coordinates_from_samples(df)
    bounds = cond_sampler.coordinate_bounds()

    w = weights / weights.sum()
    for j, p in enumerate(coords):
        lo, hi = bounds[j]
        mean = np.sum(w * coordinates[:, j])
        spread = np.sqrt(np.sum(w * (coordinates[:, j] - mean) ** 2))
        if spread < 1e-6 * (hi - lo):
            raise ValueError(
                f"Zoomer coordinate {p} has (nearly) no spread in the fit samples; "
                "remove it from the coordinates."
            )

    zoomer = Zoomer(engine_seed=seed, params=coords)
    zoomer.fit(coordinates, weights, n_sig)

    return zoomer, cond_sampler, bounds


def prior_weight_diagnostics(log_prior_weights: np.ndarray) -> dict:
    """
    Summary of a bank's prior weights, to catch weight blow-ups before waveforms are
    generated.

    Parameters
    ----------
    log_prior_weights
        Log target prior density minus log proposal density, per bank sample.

    Returns
    -------
    dict
        n_samples, n_nonfinite, n_effective ((sum w)^2 / sum w^2 over the finite
        weights), efficiency (n_effective / n_samples), max_weight_fraction (largest
        weight over the sum) and log_weight_quantiles (0, 0.01, 0.5, 0.99, 1).
    """
    lw = np.asarray(log_prior_weights, dtype=float)
    finite = np.isfinite(lw)
    if not finite.any():
        return {
            "n_samples": int(len(lw)),
            "n_nonfinite": int(len(lw)),
            "n_effective": 0.0,
            "efficiency": 0.0,
            "max_weight_fraction": float("nan"),
            "log_weight_quantiles": {},
        }
    w = np.exp(lw[finite] - lw[finite].max())
    n_eff = float(w.sum() ** 2 / np.sum(w**2))
    return {
        "n_samples": int(len(lw)),
        "n_nonfinite": int((~finite).sum()),
        "n_effective": n_eff,
        "efficiency": n_eff / max(len(lw), 1),
        "max_weight_fraction": float(w.max() / w.sum()),
        "log_weight_quantiles": {
            str(q): float(np.quantile(lw[finite], q))
            for q in (0.0, 0.01, 0.5, 0.99, 1.0)
        },
    }


def prior_kwargs_from_bank_config(bank_config: dict) -> dict:
    """
    `ConditionalPriorSampler` arguments from a bank_config.json.

    Parameters
    ----------
    bank_config
        Contents of bank_config.json. The chirp-mass range may be spelled
        `mchirp_range`, `mchirp_min`/`mchirp_max` or `min_mchirp`/`max_mchirp`.

    Returns
    -------
    dict
        mchirp_range, q_min, q_max (default 1) and f_ref.

    Raises
    ------
    KeyError
        If the chirp-mass range, q_min or f_ref is missing.
    """
    if "mchirp_range" in bank_config:
        mchirp_range = tuple(bank_config["mchirp_range"])
    elif "mchirp_min" in bank_config and "mchirp_max" in bank_config:
        mchirp_range = (bank_config["mchirp_min"], bank_config["mchirp_max"])
    elif "min_mchirp" in bank_config and "max_mchirp" in bank_config:
        mchirp_range = (bank_config["min_mchirp"], bank_config["max_mchirp"])
    else:
        raise KeyError(
            "bank_config has no chirp-mass range (mchirp_range, mchirp_min/mchirp_max "
            "or min_mchirp/max_mchirp)."
        )
    missing = [k for k in ("q_min", "f_ref") if k not in bank_config]
    if missing:
        raise KeyError(f"bank_config lacks {missing}.")
    return {
        "mchirp_range": tuple(float(m) for m in mchirp_range),
        "q_min": bank_config["q_min"],
        "q_max": bank_config.get("q_max", 1.0),
        "f_ref": bank_config["f_ref"],
    }


def is_aligned_spin_approximant(approximant: str) -> bool:
    """
    Whether a cogwheel approximant has aligned spins only.

    Parameters
    ----------
    approximant
        A key of `cogwheel.waveform.APPROXIMANTS`.

    Returns
    -------
    bool
        Its `aligned_spins` flag.
    """
    from cogwheel import waveform

    if approximant not in waveform.APPROXIMANTS:
        raise ValueError(f"Unknown approximant {approximant}.")
    return bool(waveform.APPROXIMANTS[approximant].aligned_spins)


def hellinger_distance(xs, ys, logp, logq):
    """Estimate Hellinger distance H = sqrt(1 - BC)."""
    lp_x, lq_x = logp(xs), logq(xs)
    logden_x = np.logaddexp(lp_x, lq_x)
    w_x = np.exp(np.log(2.0) + 0.5 * (lp_x + lq_x) - logden_x)
    bc_x = np.mean(w_x[np.isfinite(w_x)])

    lp_y, lq_y = logp(ys), logq(ys)
    logden_y = np.logaddexp(lp_y, lq_y)
    w_y = np.exp(np.log(2.0) + 0.5 * (lp_y + lq_y) - logden_y)
    bc_y = np.mean(w_y[np.isfinite(w_y)])

    BC = 0.5 * (bc_x + bc_y)
    BC = float(np.clip(BC, 0.0, 1.0))
    return float(np.sqrt(1.0 - BC))


def _check_bounds(bounds: dict, expected: dict, params) -> None:
    """Raise ValueError unless `bounds` equals `expected` (to 1e-9 of each width)."""
    if set(bounds) != set(expected):
        raise ValueError(
            f"bounds cover dimensions {sorted(bounds)}, expected {sorted(expected)} "
            f"for coordinates {params}."
        )
    for i, (lo, hi) in expected.items():
        got = bounds[i]
        tol = 1e-9 * (hi - lo)
        if (
            got[0] is None
            or got[1] is None
            or abs(got[0] - lo) > tol
            or abs(got[1] - hi) > tol
        ):
            raise ValueError(
                f"bounds of {params[i]} are {tuple(got)}, but must equal its range "
                f"{(lo, hi)}: other bounds would bias the prior weights."
            )


def draw_from_zoomer(
    zoomer: Zoomer,
    cond_sampler: ConditionalPriorSampler,
    bounds: Optional[dict],
    n_samples: int,
    seed: Optional[int],
) -> pd.DataFrame:
    """
    Draw a bank from a zoomer and a conditional sampler, with importance weights.

    The Zoomer coordinates are drawn from the Gaussian truncated to `bounds` and mapped
    to sampled parameters (`ConditionalPriorSampler.samples_from_coordinates`: a folded
    coordinate gets a random sign, a periodic one is rotated back by its centre angle).
    The other sampled parameters are drawn uniformly by `cond_sampler`.

    Parameters
    ----------
    zoomer
        Fitted Gaussian; `zoomer.params` None means (mchirp, lnq, chieff).
    cond_sampler
        Conditional sampler whose `zoom_params` equal the Zoomer's coordinates.
    bounds
        Bounds of the Zoomer coordinates. None: `cond_sampler.coordinate_bounds()`.
        Given bounds must equal those (to 1e-9 of each width): narrower bounds would
        leave part of the prior without proposal, wider ones would draw outside it.
    n_samples
        Bank size.
    seed
        Seed of the random signs of folded coordinates only (None: fresh entropy). The
        Gaussian draws are seeded by `zoomer.engine_seed` and the uniform draws by
        `cond_sampler.seed`; both engines are re-created on every call, so repeated
        calls with the same inputs return the same bank.

    Returns
    -------
    pd.DataFrame
        Standard and sampled parameters, and `log_prior_weights`: the log target prior
        density minus the log proposal density, both over all sampled parameters.
    """
    params = tuple(zoomer.params) if zoomer.params is not None else DEFAULT_ZOOM_PARAMS
    if tuple(cond_sampler.zoom_params) != params:
        raise ValueError(
            f"Zoomer coordinates {params} differ from the conditional sampler's "
            f"zoom_params {tuple(cond_sampler.zoom_params)}."
        )
    if zoomer.mean is not None and len(zoomer.mean) != len(params):
        raise ValueError(
            f"Zoomer has {len(zoomer.mean)} dimensions but coordinates {params}."
        )
    expected = cond_sampler.coordinate_bounds()
    if bounds is None:
        bounds = expected
    else:
        _check_bounds(bounds, expected, params)
    samples, gaussian_pdfs = zoomer.sample(n_samples, bounds=bounds)

    sign_rng = np.random.default_rng(None if seed is None else [seed, 1])
    fixed, log_fold = cond_sampler.samples_from_coordinates(samples, rng=sign_rng)

    df = cond_sampler.sample_given(fixed)

    for name, values in fixed.items():
        df[name] = values

    q_max = getattr(cond_sampler, "q_max", 1.0)
    mass_prior = get_mass_prior(
        mchirp_range=cond_sampler.mchirp_range,
        q_min=cond_sampler.q_min,
        q_max=q_max,
    )
    aligned_spin_prior = UniformEffectiveSpinPrior()

    # Weight = target prior density / proposal density, both over the
    # parameters the sampler actually drew (cond_sampler.remaining_sampled_params
    # plus the Zoomer coordinates). The Gaussian pdfs are normalized over `bounds`
    # (Zoomer.sample divides by the Gaussian's probability inside them).
    log_target = np.vectorize(mass_prior.lnprior)(
        df["mchirp"].values, df["lnq"].values
    ) + np.vectorize(aligned_spin_prior.lnprior)(
        df["chieff"].values,
        df["cumchidiff"].values,
        df["m1"].values,
        df["m2"].values,
    )
    inplane = cond_sampler.inplane_spin_prior
    if cond_sampler.aligned_spin:
        # Only costheta_jn is drawn among the in-plane/inclination parameters;
        # its target density is isotropic, 1 / width(costheta_jn).
        lo, hi = inplane.range_dic["costheta_jn"]
        log_target = log_target - np.log(hi - lo)
    else:
        cols = inplane.sampled_params + inplane.conditioned_on
        log_target = log_target + np.vectorize(inplane.lnprior)(
            *(df[c].values for c in cols)
        )

    log_uniform = -sum(
        np.log(hi - lo)
        for lo, hi in map(
            cond_sampler.param_range, cond_sampler.remaining_sampled_params
        )
    )
    log_proposal = np.log(gaussian_pdfs) + log_fold + log_uniform
    df["log_prior_weights"] = log_target - log_proposal

    return df


# ============================================================================
# Main script
# ============================================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Perform zoom iteration")
    parser.add_argument("--prev-run-dir", required=True, help="Previous inference run")
    parser.add_argument("--event-file", required=True, help="Event data file (.npz)")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--n-samples", type=int, default=4096, help="Number of bank samples"
    )
    parser.add_argument(
        "--approximant",
        default=None,
        help="Waveform approximant (default: that of the previous run's bank)",
    )
    parser.add_argument(
        "--bank-blocksize", type=int, default=4096, help="Waveform generation blocksize"
    )
    parser.add_argument("--n-pool", type=int, default=None, help="Number of processes")
    parser.add_argument(
        "--n-ext", type=int, default=None, help="Number of extrinsic samples"
    )
    parser.add_argument(
        "--extrinsic-samples",
        type=str,
        default=None,
        help="Path to extrinsic samples file (.feather)",
    )
    parser.add_argument(
        "--n-phi", type=int, default=100, help="Number of phi_ref samples"
    )
    parser.add_argument(
        "--n-phi-incoherent",
        type=int,
        default=None,
        help="Number of incoherent phi_ref samples (default: same as n-phi)",
    )
    parser.add_argument("--n-t", type=int, default=128, help="Number of time samples")
    parser.add_argument(
        "--inference-blocksize", type=int, default=512, help="Inference blocksize"
    )
    parser.add_argument(
        "--single-detector-blocksize",
        type=int,
        default=None,
        help="Single detector blocksize (default: same as inference-blocksize)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--n-sig",
        type=float,
        default=None,
        help="Number of standard deviations for zoomer fitting (default: None)",
    )
    parser.add_argument(
        "--zoom-params",
        default=",".join(DEFAULT_ZOOM_PARAMS),
        help="Comma-separated Zoomer coordinates "
        "(conditional_sampling.ZOOM_COORDINATES), "
        "e.g. mchirp,lnq,chieff,cumchidiff,cums1r_s1z,abs_costheta_jn "
        "(default: mchirp,lnq,chieff)",
    )
    spin_mode = parser.add_mutually_exclusive_group()
    spin_mode.add_argument(
        "--aligned-spin",
        dest="aligned_spin",
        action="store_true",
        default=None,
        help="Draw aligned-spin samples (default: from the approximant)",
    )
    spin_mode.add_argument(
        "--precessing",
        dest="aligned_spin",
        action="store_false",
        help="Draw precessing samples (default: from the approximant)",
    )
    return parser.parse_args()


def main() -> None:
    """Main workflow: fit zoomer -> create bank -> run inference."""
    args = parse_args()

    prev_run_dir = Path(args.prev_run_dir).expanduser().resolve()
    event_file = Path(args.event_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(prev_run_dir / "run_kwargs.json", encoding="utf-8") as f:
        run_kwargs = json.load(f)
    if not isinstance(run_kwargs["bank_folder"], (str, os.PathLike)):
        raise ValueError(
            "The previous run used several banks; zoom_iteration supports one bank."
        )
    bank_dir = Path(run_kwargs["bank_folder"])
    with open(bank_dir / "bank_config.json", encoding="utf-8") as f:
        bank_config = json.load(f)

    prior_kwargs = prior_kwargs_from_bank_config(bank_config)
    approximant = args.approximant or bank_config.get("approximant", "IMRPhenomXODE")
    aligned_spin = args.aligned_spin
    if aligned_spin is None:
        aligned_spin = is_aligned_spin_approximant(approximant)

    print("Fitting zoomer from previous run...")
    weighted_df = load_intrinsic_samples_from_rundir(prev_run_dir)
    zoomer, cond_sampler, bounds = fit_zoomer(
        weighted_df,
        weighted_df["weights"].values,
        prior_kwargs,
        args.seed,
        args.n_sig,
        aligned_spin=aligned_spin,
        zoom_params=tuple(p.strip() for p in args.zoom_params.split(",") if p.strip()),
    )

    zoomer.to_json(output_dir / "Zoomer.json")
    cond_sampler.to_json(output_dir / "ConditionalPriorSampler.json")
    print(f"Saved zoomer to {output_dir / 'Zoomer.json'}")

    print(f"Creating bank with {args.n_samples} samples...")
    bank_output_dir = output_dir / "bank"
    bank_output_dir.mkdir(parents=True, exist_ok=True)

    new_bank = draw_from_zoomer(zoomer, cond_sampler, bounds, args.n_samples, args.seed)
    diagnostics = prior_weight_diagnostics(new_bank["log_prior_weights"].values)
    with open(output_dir / "bank_weight_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"Prior-weight diagnostics: {diagnostics}")

    samples_path = bank_output_dir / "intrinsic_sample_bank.feather"
    new_bank.to_feather(samples_path)

    bank_config.setdefault("q_max", 1.0)
    bank_config.update(
        {
            "bank_size": len(new_bank),
            "approximant": approximant,
            "zoom": {
                "zoom_params": list(cond_sampler.zoom_params),
                "angle_offsets": cond_sampler.angle_offsets,
                "aligned_spin": aligned_spin,
                "n_sig": args.n_sig,
                "seed": args.seed,
                "prev_run_dir": str(prev_run_dir),
            },
        }
    )
    with open(bank_output_dir / "bank_config.json", "w", encoding="utf-8") as f:
        json.dump(bank_config, f, indent=2)
    print(f"Created bank at {samples_path}")

    print("Generating waveforms...")
    n_pool = args.n_pool if args.n_pool is not None else max(1, os.cpu_count() or 1)
    waveform_banks.create_waveform_bank_from_samples(
        samples_path=samples_path,
        bank_config_path=bank_output_dir / "bank_config.json",
        waveform_dir=bank_output_dir / "waveforms",
        n_pool=n_pool,
        blocksize=args.bank_blocksize,
        approximant=approximant,
    )
    print(f"Generated waveforms in {bank_output_dir / 'waveforms'}")

    print("Running inference...")
    event_data = data.EventData.from_npz(filename=event_file)

    extrinsic_samples_path = None
    if args.extrinsic_samples is not None:
        extrinsic_samples_path = Path(args.extrinsic_samples).expanduser().resolve()
        if not extrinsic_samples_path.exists():
            raise ValueError(
                f"Extrinsic samples file not found: {extrinsic_samples_path}"
            )
        extrinsic_df = pd.read_feather(extrinsic_samples_path)
        n_ext = len(extrinsic_df)
    elif args.n_ext is None:
        if (prev_run_dir / "extrinsic_samples.feather").exists():
            extrinsic_samples_path = prev_run_dir / "extrinsic_samples.feather"
            extrinsic_df = pd.read_feather(extrinsic_samples_path)
            n_ext = len(extrinsic_df)
        else:
            raise ValueError(
                "n_ext is required unless --extrinsic-samples is provided or extrinsic_samples.feather exists in prev_run_dir"
            )
    else:
        n_ext = args.n_ext

    inference_kwargs = {
        "event_dir": str(output_dir),
        "event": event_data,
        "bank_folder": str(bank_output_dir),
        "n_int": len(new_bank),
        "n_ext": n_ext,
        "n_phi": args.n_phi,
        "n_phi_incoherent": args.n_phi_incoherent,
        "n_t": args.n_t,
        "blocksize": args.inference_blocksize,
        "single_detector_blocksize": args.single_detector_blocksize
        if args.single_detector_blocksize is not None
        else args.inference_blocksize,
        "seed": args.seed,
    }

    if extrinsic_samples_path is not None:
        inference_kwargs["extrinsic_samples"] = str(extrinsic_samples_path)

    rundir = inference.run(**inference_kwargs)
    rundir = Path(rundir)

    with open(rundir / "run_kwargs.json", encoding="utf-8") as f:
        kwargs = json.load(f)
    kwargs["prev_run_dir"] = str(prev_run_dir)
    with open(rundir / "run_kwargs.json", "w", encoding="utf-8") as f:
        json.dump(kwargs, f, indent=2)

    prev_zoomer_paths = [
        prev_run_dir.parent / "Zoomer.json",
        prev_run_dir / "Zoomer.json",
    ]
    prev_zoomer_path = None
    for path in prev_zoomer_paths:
        if path.exists():
            prev_zoomer_path = path
            break

    if prev_zoomer_path is not None:
        prev_zoomer = Zoomer.from_json(prev_zoomer_path)
        same_coordinates = tuple(prev_zoomer.params or DEFAULT_ZOOM_PARAMS) == tuple(
            zoomer.params
        )
        if not same_coordinates or cond_sampler.periodic_zoom_params:
            # Different coordinates, or angle offsets that may differ between the two
            # fits: no Hellinger distance.
            prev_zoomer_path = None
    if prev_zoomer_path is not None:
        xs_old, _ = prev_zoomer.sample(1000, bounds=bounds)
        xs_new, _ = zoomer.sample(1000, bounds=bounds)
        hellinger = hellinger_distance(
            xs_old, xs_new, prev_zoomer.distribution.logpdf, zoomer.distribution.logpdf
        )
        summary_path = rundir / "summary_results.json"
        if summary_path.exists():
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            summary["hellinger_distance"] = hellinger
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=4)

    print(f"Inference complete. Results in {rundir}")


if __name__ == "__main__":
    main()
