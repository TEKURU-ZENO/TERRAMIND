"""Domain shift estimation and test-time adaptive normalization (AdaBN).

This module addresses distribution shifts between training regions and unseen
test events / continents (such as Bolivia, Somalia, and Pakistan) without requiring
ground truth labels at test time.

Methods:
1. DomainShiftEstimator: Profiles source channel/feature moments and computes
   Wasserstein/standardised moment distance to detect distribution shifts.
2. adapt_batch_norm (AdaBN): Adapts BatchNorm running mean and variance to the
   unseen target domain chips at inference time (Li et al., 2018; Schneider et al., 2020).
3. evaluate_domain_adaptation: Compares standard fixed-BN performance against
   domain-shift-aware adapted performance on unseen holdout regions.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from terramind.ingestion import sen1floods11 as s1f11
from terramind.training import train_baseline as tb


class DomainShiftEstimator:
    """Estimates domain shift between source training data and target test chips."""

    def __init__(self, source_means: np.ndarray, source_stds: np.ndarray):
        self.source_means = np.asarray(source_means, dtype=np.float32)
        self.source_stds = np.asarray(source_stds, dtype=np.float32) + 1e-6

    @classmethod
    def from_pairs(cls, pairs: list[tuple[Path, Path]], modality: str = "s1") -> DomainShiftEstimator:
        """Profile source domain band statistics (e.g. from the 252 training chips)."""
        means, stds = [], []
        for s1_path, label_path in pairs:
            img, lab = tb.cached_chip(s1_path, label_path, modality, common_mask=False)
            valid = lab != tb.IGNORE_INDEX
            if valid.sum() == 0:
                continue
            # img shape: [C, H, W]
            c_means = [float(img[c][valid].mean()) for c in range(img.shape[0])]
            c_stds = [float(img[c][valid].std()) for c in range(img.shape[0])]
            means.append(c_means)
            stds.append(c_stds)
        m = np.mean(means, axis=0) if means else np.zeros(2, dtype=np.float32)
        s = np.mean(stds, axis=0) if stds else np.ones(2, dtype=np.float32)
        return cls(m, s)

    def compute_shift(self, pairs: list[tuple[Path, Path]], modality: str = "s1") -> dict[str, Any]:
        """Compute standardised moment distance (Wasserstein-1 proxy) for target chips."""
        if not pairs:
            return {"distance": 0.0, "shift_detected": False, "target_means": [], "target_stds": []}
        t_means, t_stds = [], []
        for s1_path, label_path in pairs:
            img, lab = tb.cached_chip(s1_path, label_path, modality, common_mask=False)
            valid = lab != tb.IGNORE_INDEX
            if valid.sum() == 0:
                continue
            t_means.append([float(img[c][valid].mean()) for c in range(img.shape[0])])
            t_stds.append([float(img[c][valid].std()) for c in range(img.shape[0])])
        if not t_means:
            return {"distance": 0.0, "shift_detected": False, "target_means": [], "target_stds": []}

        target_m = np.mean(t_means, axis=0)
        target_s = np.mean(t_stds, axis=0)

        # Standardised distribution distance across input channels:
        mean_diff = np.abs(target_m - self.source_means) / self.source_stds
        std_diff = np.abs(target_s - self.source_stds) / self.source_stds
        distance = float(np.mean(mean_diff + std_diff))

        return {
            "distance": round(distance, 4),
            "shift_detected": bool(distance > 0.5),
            "target_means": [round(float(x), 4) for x in target_m],
            "target_stds": [round(float(x), 4) for x in target_s],
            "source_means": [round(float(x), 4) for x in self.source_means],
            "source_stds": [round(float(x), 4) for x in self.source_stds],
        }


def adapt_batch_norm(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    batch_size: int = 4,
) -> nn.Module:
    """Perform label-free Test-Time Adaptation via Adaptive Batch Normalization (AdaBN).

    Resets running mean and variance in all BatchNorm layers and updates them using
    unlabelled target domain chips, aligning activation distributions to the target domain.
    Weights and biases are left unchanged.
    """
    adapted = copy.deepcopy(model)
    bn_count = 0
    for m in adapted.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.reset_running_stats()
            m.momentum = None  # Cumulative moving average over all target chips
            bn_count += 1

    if bn_count == 0 or not target_pairs:
        return adapted

    adapted.to(device)
    adapted.train()  # In train mode, BatchNorm estimates batch statistics and updates running stats

    ds = tb.FloodChips(target_pairs, crop=None, augment=False, modality=modality)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for img, _, _ in loader:
            img = img.to(device)
            adapted(img)

    adapted.eval()
    return adapted


def evaluate_domain_adaptation(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    source_estimator: DomainShiftEstimator | None = None,
) -> dict[str, Any]:
    """Compare standard fixed-BN inference against domain-shift-aware AdaBN."""
    # 1. Standard evaluation (frozen training statistics)
    model.eval()
    standard_res = tb.evaluate(model, target_pairs, device, modality=modality)

    # 2. Test-time domain-adapted evaluation
    adapted_model = adapt_batch_norm(model, target_pairs, device, modality=modality)
    adapted_res = tb.evaluate(adapted_model, target_pairs, device, modality=modality)

    # 3. Domain shift metrics
    shift_info = (
        source_estimator.compute_shift(target_pairs, modality=modality)
        if source_estimator
        else {"distance": None, "shift_detected": None}
    )

    std_iou = standard_res["pooled"]["iou"]
    ada_iou = adapted_res["pooled"]["iou"]

    return {
        "chips": len(target_pairs),
        "standard_iou": std_iou,
        "adapted_iou": ada_iou,
        "gain": ada_iou - std_iou if (ada_iou is not None and std_iou is not None) else 0.0,
        "standard_f1": standard_res["pooled"]["f1"],
        "adapted_f1": adapted_res["pooled"]["f1"],
        "domain_shift": shift_info,
        "per_event": {
            event: {
                "standard_iou": standard_res["per_event"].get(event, {}).get("iou"),
                "adapted_iou": adapted_res["per_event"].get(event, {}).get("iou"),
                "gain": (
                    adapted_res["per_event"].get(event, {}).get("iou", 0.0)
                    - standard_res["per_event"].get(event, {}).get("iou", 0.0)
                ),
            }
            for event in sorted(standard_res["per_event"].keys())
        },
    }
