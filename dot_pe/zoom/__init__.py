"""Zoom module for fitting and sampling multivariate Gaussian distributions."""

from dot_pe.zoom.conditional_sampling import (
    DEFAULT_ZOOM_PARAMS,
    ZOOM_COORDINATES,
    ConditionalPriorSampler,
)
from dot_pe.zoom.zoom import Bounds, Zoomer
from dot_pe.zoom.zoom_iteration import (
    check_bounds,
    draw_from_zoomer,
    ensure_sampled_columns,
    fit_zoomer,
    hellinger_distance,
    main,
    parse_args,
    prior_kwargs_from_bank_config,
    prior_weight_diagnostics,
)

__all__ = [
    "Bounds",
    "ConditionalPriorSampler",
    "DEFAULT_ZOOM_PARAMS",
    "ZOOM_COORDINATES",
    "Zoomer",
    "check_bounds",
    "draw_from_zoomer",
    "ensure_sampled_columns",
    "fit_zoomer",
    "hellinger_distance",
    "main",
    "parse_args",
    "prior_kwargs_from_bank_config",
    "prior_weight_diagnostics",
]
