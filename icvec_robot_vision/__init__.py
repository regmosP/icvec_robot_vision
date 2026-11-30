"""Instruction-conditioned, cross-view evidence calibration for robot vision."""

from .icvec import (
    Calibrator,
    Candidate,
    ConformalDecision,
    InstanceHypothesis,
    SplitConformalSelector,
    calibration_threshold,
    fuse_instances,
    masked_depth_to_world_points,
    rank_instances,
    select_singleton,
)

__all__ = [
    "Calibrator",
    "Candidate",
    "ConformalDecision",
    "InstanceHypothesis",
    "SplitConformalSelector",
    "calibration_threshold",
    "fuse_instances",
    "masked_depth_to_world_points",
    "rank_instances",
    "select_singleton",
]
