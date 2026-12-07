"""
BTS-GC: Barycenter-Tempered Subspace Geodesic Calibration for Long-Tailed Recognition
with Frozen Remote Sensing Foundation Models (IEEE GRSL).

Author: Jiansong Feng (School of Intelligent Engineering, Fuzhou University of
International Studies and Trade; ORCID: 0009-0006-9932-3695)
"""

from .whitener import TemperedSubspaceWhitener, anisotropy_diagnostics
from .geodesic import (
    sphere_log_map,
    sphere_exp_map,
    parallel_transport_cov,
    givens_transport_batch,
    build_geodesic_covariances,
)
from .classifier import (
    CosineResidualHead,
    fit_single_bts_mgf,
    run_bts_gc_valselect,
    run_ts_bogc,
)
from .baselines import (
    evaluate_longtail,
    AwaisSmallMLP,
    run_awais_pipeline,
    run_fecam_baseline,
)
from .splits import (
    SEEDS,
    make_exponential_longtail_split,
    make_natural_fraction_split,
    make_opensarship_lt_split,
    make_spatially_disjoint_hsi_split,
)

__version__ = "1.0.0"
__all__ = [
    "SEEDS",
    "TemperedSubspaceWhitener",
    "anisotropy_diagnostics",
    "sphere_log_map",
    "sphere_exp_map",
    "parallel_transport_cov",
    "givens_transport_batch",
    "build_geodesic_covariances",
    "CosineResidualHead",
    "fit_single_bts_mgf",
    "run_bts_gc_valselect",
    "run_ts_bogc",
    "evaluate_longtail",
    "AwaisSmallMLP",
    "run_awais_pipeline",
    "run_fecam_baseline",
    "make_exponential_longtail_split",
    "make_natural_fraction_split",
    "make_opensarship_lt_split",
    "make_spatially_disjoint_hsi_split",
]
