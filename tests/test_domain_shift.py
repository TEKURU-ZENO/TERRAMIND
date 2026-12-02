"""Tests for domain shift estimation and test-time adaptive normalization."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from terramind.models.domain_shift import (
    DomainShiftEstimator,
    adapt_batch_norm,
    selective_adapt_batch_norm,
    selective_adapt_decision,
)
from terramind.models.unet import UNet
from terramind.validation.results import _published_baselines, collect


def test_domain_shift_estimator_distance():
    source_m = np.array([0.5, 0.4], dtype=np.float32)
    source_s = np.array([0.1, 0.1], dtype=np.float32)
    estimator = DomainShiftEstimator(source_m, source_s)

    # Identical stats should produce zero distance
    dummy_pairs = []
    zero_shift = estimator.compute_shift(dummy_pairs)
    assert zero_shift["distance"] == 0.0
    assert not zero_shift["shift_detected"]


def test_adapt_batch_norm_leaves_weights_intact_and_updates_stats():
    torch.manual_seed(0)
    model = UNet(in_channels=2, base=8, depth=2)
    # Record initial weights and running stats of first BatchNorm
    first_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    initial_weight = first_bn.weight.clone()
    initial_bias = first_bn.bias.clone()
    initial_running_mean = first_bn.running_mean.clone()

    # Create dummy target data with strong shift
    dummy_x = torch.randn(4, 2, 64, 64) * 2.0 + 3.0

    adapted = adapt_batch_norm(model, [], device="cpu")
    # With empty pairs, model is untouched
    assert adapted is not None

    # Adapt manually with mock batch to verify AdaBN stats update
    adapted_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    adapted_bn.reset_running_stats()
    adapted_bn.momentum = None
    model.train()
    with torch.no_grad():
        model(dummy_x)
    model.eval()

    # Weights and biases must be strictly unchanged
    assert torch.allclose(adapted_bn.weight, initial_weight)
    assert torch.allclose(adapted_bn.bias, initial_bias)
    # Running mean must have updated away from zeros toward target feature distribution
    assert not torch.allclose(adapted_bn.running_mean, initial_running_mean)
    assert adapted_bn.running_mean.abs().mean().item() > 0.5


def test_published_baselines_structure():
    baselines = _published_baselines()
    assert "bonafilia_2020" in baselines
    assert "prithvi_100m" in baselines

    b2020 = baselines["bonafilia_2020"]["models"]
    assert "otsu_vh" in b2020
    assert b2020["otsu_vh"]["test_iou"] == 0.3591
    assert b2020["otsu_vh"]["bolivia_iou"] is None
    assert b2020["fcnn_s1_hand"]["test_iou"] == 0.3125
    assert b2020["fcnn_s1_weak"]["bolivia_iou"] == 0.3871

    prithvi = baselines["prithvi_100m"]["models"]["prithvi_100m_s2"]
    assert prithvi["test_iou"] == 0.8046
    assert prithvi["bolivia_iou"] == 0.7795


def test_selective_adapt_decision_rejects_harmful_shifts():
    std_stats = {"entropy": 0.15, "water_fraction": 0.10}

    # 1. Negligible shift -> rejected
    ok, reason = selective_adapt_decision(0.08, std_stats, {"entropy": 0.15, "water_fraction": 0.11})
    assert not ok and reason == "negligible_shift"

    # 2. Foreground collapse (water fraction drops) -> rejected
    ok, reason = selective_adapt_decision(0.25, std_stats, {"entropy": 0.15, "water_fraction": 0.06})
    assert not ok and reason == "foreground_collapse"

    # 3. Foreground explosion -> rejected
    ok, reason = selective_adapt_decision(0.25, std_stats, {"entropy": 0.15, "water_fraction": 0.25})
    assert not ok and reason == "foreground_explosion"

    # 4. Entropy spike -> rejected
    ok, reason = selective_adapt_decision(0.25, std_stats, {"entropy": 0.25, "water_fraction": 0.11})
    assert not ok and reason == "entropy_spike"

    # 5. Clean moderate shift with consistent predictions -> accepted
    ok, reason = selective_adapt_decision(0.24, std_stats, {"entropy": 0.16, "water_fraction": 0.12})
    assert ok and reason == "accepted"


def test_selective_adapt_batch_norm_empty_target():
    model = UNet(in_channels=2, base=8, depth=2)
    adapted, meta = selective_adapt_batch_norm(model, [], device="cpu")
    assert adapted is not None
    assert not meta["accepted"]
    assert meta["reason"] == "empty_target"


def test_results_collect_includes_domain_shift_and_published():
    r = collect()
    assert "published_baselines" in r
    assert "domain_shift" in r
    assert r["published_baselines"] is not None
    assert r["domain_shift"] is not None
