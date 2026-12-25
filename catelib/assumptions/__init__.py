"""Pre-fit design checks. Remedies are always explicit."""

from .design import check_consistency, peer_exposure
from .checks import AssumptionReport, check_assumptions
from .overlap import propensity_scores, feasible_actions, overlap_weights, trim_overlap
from .balance import check_balance, match_groups
from .graph import check_dag
from .measurement import measurement_check, regression_calibration, simex
from .missingness import check_missingness, multiple_imputation, observation_weights


def check_overlap(data, **kwargs):
    """Return the joint support table for the requested action windows."""
    return check_assumptions(data, **kwargs).support
