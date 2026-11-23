"""Presence calibration and the fixed label-free acquisition policy."""

import torch

from .model import StegaNetPipeline


def select_presence_threshold(probabilities: torch.Tensor, targets: torch.Tensor, minimum_recall: float = .99) -> float:
    """Most selective empirical threshold, including scores below 0.1."""
    if probabilities.ndim != 1 or targets.shape != probabilities.shape or not 0 < minimum_recall <= 1:
        raise ValueError("probabilities/targets must be matching vectors with recall in (0,1]")
    positives = probabilities[targets.bool()]
    if not positives.numel():
        raise ValueError("presence calibration requires positive examples")
    thresholds = torch.cat((probabilities.new_zeros(1), probabilities)).unique()
    recall = (positives[:, None] >= thresholds[None]).float().mean(0)
    return float(thresholds[recall >= minimum_recall].max())


@torch.no_grad()
def calibrate_refinement(model: StegaNetPipeline, device: torch.device) -> dict:
    """The pilot search policy is fixed; no labelled gain tuning remains."""
    return dict(method="label-free pilot-only multiscale search", starts=48, retained=4,
                radii_px=[6., 4., 1.5], gradient_steps_per_round=16,
                max_phase_candidates=model.max_phase_candidates,
                objective="pilot-only peak Z-score + 0.35*carrier energy Z-score + 0.25*in-band energy fraction",
                note="No labelled refinement calibration; only presence/temperature use a disjoint labelled development set.")
