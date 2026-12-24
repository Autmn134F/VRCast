"""Canonical body estimation entry points for the live and recorded-video paths."""

from human_fit import HumanPose
from human_offline import OfflinePose, calibrate_proportions

__all__ = ["HumanPose", "OfflinePose", "calibrate_proportions"]
