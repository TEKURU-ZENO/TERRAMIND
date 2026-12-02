"""Domain shift estimation and selective test-time adaptive normalization (Selective AdaBN).

This module addresses covariate distribution shifts between source training regions
and unseen test events / continents without requiring ground-truth labels at inference.

Methods:
1. DomainShiftEstimator: Profiles source channel moments and computes a standardised
   moment distance D_shift to detect distribution shifts.
2. blend_batch_norm / adapt_batch_norm: Updates BatchNorm running moments toward target
   domain chips with prior blending alpha in (0, 1] (Li et al., 2018; Schneider et al., 2020).
3. selective_adapt_batch_norm: Applies label-free gating (minimum shift threshold, prior
   shrinkage on extreme shifts, and unsupervised entropy / water-fraction consistency checks)
   to accept helpful adaptations and reject harmful ones.
4. evaluate_domain_adaptation: Compares Standard Fixed-BN, Blind AdaBN, and Selective AdaBN.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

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
            means.append([float(img[c][valid].mean()) for c in range(img.shape[0])])
            stds.append([float(img[c][valid].std()) for c in range(img.shape[0])])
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


def blend_batch_norm(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    alpha: float = 1.0,
    batch_size: int = 4,
) -> nn.Module:
    """Update BatchNorm running stats toward target domain chips with prior blending alpha in (0, 1].

    alpha=1.0 performs full AdaBN (replacing source running moments with target batch moments).
    0 < alpha < 1 blends source running moments with target moments to guard against instability
    on extreme shifts or small batches. Network weights and biases remain strictly unchanged.
    """
    adapted = copy.deepcopy(model).to(device)
    bn_layers = [m for m in adapted.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
    if not bn_layers or not target_pairs or alpha <= 0.0:
        adapted.eval()
        return adapted

    tgt = copy.deepcopy(model).to(device)
    for m in tgt.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.reset_running_stats()
            m.momentum = None
    tgt.train()

    ds = tb.FloodChips(target_pairs, crop=None, augment=False, modality=modality)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for img, _, _ in loader:
            tgt(img.to(device))

    for m_ad, m_tgt in zip(adapted.modules(), tgt.modules()):
        if isinstance(m_ad, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m_ad.running_mean.copy_((1.0 - alpha) * m_ad.running_mean + alpha * m_tgt.running_mean)
            m_ad.running_var.copy_((1.0 - alpha) * m_ad.running_var + alpha * m_tgt.running_var)

    adapted.eval()
    return adapted


def adapt_batch_norm(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    batch_size: int = 4,
) -> nn.Module:
    """Full blind AdaBN (alpha=1.0) preserving backward compatibility."""
    return blend_batch_norm(model, target_pairs, device, modality=modality, alpha=1.0, batch_size=batch_size)


@torch.no_grad()
def unsupervised_prediction_stats(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    batch_size: int = 8,
) -> dict[str, float]:
    """Compute label-free mean pixel entropy and predicted water fraction on target chips."""
    if not target_pairs:
        return {"entropy": 0.0, "water_fraction": 0.0}
    model.eval()
    ds = tb.FloodChips(target_pairs, crop=None, augment=False, modality=modality)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    ent_sum, wf_sum, n_pix = 0.0, 0.0, 0
    for img, lab, _ in loader:
        img = img.to(device)
        probs = torch.softmax(model(img), dim=1)
        valid = (lab != tb.IGNORE_INDEX).to(device)
        if valid.sum() == 0:
            continue
        pv = probs.permute(0, 2, 3, 1)[valid]
        ent = -(pv * torch.log(pv.clamp_min(1e-7))).sum(dim=-1)
        ent_sum += float(ent.sum())
        wf_sum += float((probs[:, 1][valid] > 0.5).float().sum())
        n_pix += int(valid.sum())
    return {
        "entropy": ent_sum / max(n_pix, 1),
        "water_fraction": wf_sum / max(n_pix, 1),
    }


def selective_adapt_decision(
    shift_distance: float,
    stats_std: dict[str, float],
    stats_cand: dict[str, float],
    min_shift: float = 0.15,
    max_entropy_rise: float = 0.035,
    max_wf_ratio: float = 1.5,
    max_wf_abs: float = 0.03,
) -> tuple[bool, str]:
    """Label-free gate deciding whether candidate BN adaptation should be accepted."""
    if shift_distance < min_shift:
        return False, "negligible_shift"
    wf0, wf1 = stats_std["water_fraction"], stats_cand["water_fraction"]
    if wf1 < wf0:
        return False, "foreground_collapse"
    if wf1 > max(wf0 * max_wf_ratio, wf0 + max_wf_abs):
        return False, "foreground_explosion"
    if (stats_cand["entropy"] - stats_std["entropy"]) > max_entropy_rise:
        return False, "entropy_spike"
    return True, "accepted"


def selective_adapt_batch_norm(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    source_estimator: DomainShiftEstimator | None = None,
    min_shift: float = 0.15,
    extreme_shift: float = 0.50,
    batch_size: int = 4,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply label-free Selective AdaBN with shift-scaled blending and consistency gating."""
    shift_info = (
        source_estimator.compute_shift(target_pairs, modality=modality)
        if source_estimator is not None
        else {"distance": 0.25, "shift_detected": False}
    )
    dist = float(shift_info.get("distance") or 0.0)
    if dist < min_shift or not target_pairs:
        return copy.deepcopy(model).to(device).eval(), {
            "accepted": False,
            "reason": "negligible_shift" if target_pairs else "empty_target",
            "alpha": 0.0,
            "domain_shift": shift_info,
        }

    alpha = 1.0 if dist <= extreme_shift else 0.25
    stats_std = unsupervised_prediction_stats(model, target_pairs, device, modality=modality)
    cand = blend_batch_norm(
        model, target_pairs, device, modality=modality, alpha=alpha, batch_size=batch_size
    )
    stats_cand = unsupervised_prediction_stats(cand, target_pairs, device, modality=modality)

    accepted, reason = selective_adapt_decision(dist, stats_std, stats_cand, min_shift=min_shift)
    chosen = cand if accepted else copy.deepcopy(model).to(device).eval()
    return chosen, {
        "accepted": accepted,
        "reason": reason,
        "alpha": alpha if accepted else 0.0,
        "candidate_alpha": alpha,
        "entropy_std": round(stats_std["entropy"], 4),
        "entropy_cand": round(stats_cand["entropy"], 4),
        "wf_std": round(stats_std["water_fraction"], 4),
        "wf_cand": round(stats_cand["water_fraction"], 4),
        "domain_shift": shift_info,
    }


def evaluate_domain_adaptation(
    model: nn.Module,
    target_pairs: list[tuple[Path, Path]],
    device: str,
    modality: str = "s1",
    source_estimator: DomainShiftEstimator | None = None,
) -> dict[str, Any]:
    """Compare Standard Fixed-BN, Blind AdaBN, and Selective AdaBN on target chips."""
    model.eval()
    standard_res = tb.evaluate(model, target_pairs, device, modality=modality)

    blind_model = adapt_batch_norm(model, target_pairs, device, modality=modality)
    blind_res = tb.evaluate(blind_model, target_pairs, device, modality=modality)

    selective_model, meta = selective_adapt_batch_norm(
        model, target_pairs, device, modality=modality, source_estimator=source_estimator
    )
    selective_res = (
        standard_res
        if not meta["accepted"]
        else tb.evaluate(selective_model, target_pairs, device, modality=modality)
    )

    std_iou = standard_res["pooled"]["iou"]
    blind_iou = blind_res["pooled"]["iou"]
    sel_iou = selective_res["pooled"]["iou"]

    return {
        "chips": len(target_pairs),
        "standard_iou": std_iou,
        "blind_adapted_iou": blind_iou,
        "adapted_iou": sel_iou,
        "blind_gain": (blind_iou - std_iou) if (blind_iou is not None and std_iou is not None) else 0.0,
        "gain": (sel_iou - std_iou) if (sel_iou is not None and std_iou is not None) else 0.0,
        "standard_f1": standard_res["pooled"]["f1"],
        "adapted_f1": selective_res["pooled"]["f1"],
        "gate": {k: v for k, v in meta.items() if k != "domain_shift"},
        "domain_shift": meta["domain_shift"],
    }
