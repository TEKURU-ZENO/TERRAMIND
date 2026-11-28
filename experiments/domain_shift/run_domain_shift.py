"""Run domain shift evaluation and test-time adaptation across holdout regions."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from terramind.config import repo_root
from terramind.ingestion import sen1floods11 as s1f11
from terramind.models.domain_shift import (
    DomainShiftEstimator,
    evaluate_domain_adaptation,
)
from terramind.models.unet import UNet
from terramind.training.runs import select_runs
from terramind.training.train_baseline import CHANNELS


def evaluate_modality(modality: str = "s1", device: str = "cpu") -> dict:
    runs = select_runs(modality)
    if not runs:
        return {}
    run_dir, report = list(runs.values())[0]
    model_path = run_dir / "model.pt"

    in_ch = CHANNELS[modality]
    model = UNet(in_channels=in_ch)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    # 1. Profile source domain training statistics
    train_pairs = s1f11.available_pairs("train")
    estimator = DomainShiftEstimator.from_pairs(train_pairs, modality=modality)

    results = {
        "modality": modality,
        "source_means": [round(float(x), 4) for x in estimator.source_means],
        "source_stds": [round(float(x), 4) for x in estimator.source_stds],
    }

    # 2. Evaluate Unseen Bolivia Holdout
    bolivia_pairs = s1f11.available_pairs("bolivia")
    bolivia_eval = evaluate_domain_adaptation(
        model, bolivia_pairs, device, modality=modality, source_estimator=estimator
    )
    results["bolivia"] = bolivia_eval

    # 3. Evaluate Full Test Split
    test_pairs = s1f11.available_pairs("test")
    test_eval = evaluate_domain_adaptation(
        model, test_pairs, device, modality=modality, source_estimator=estimator
    )
    results["test"] = test_eval

    # 4. Per-event breakdown
    events = {}
    for event_name in sorted({s1f11.event_of(p[0].name) for p in test_pairs}):
        ev_pairs = [p for p in test_pairs if s1f11.event_of(p[0].name) == event_name]
        ev_eval = evaluate_domain_adaptation(
            model, ev_pairs, device, modality=modality, source_estimator=estimator
        )
        events[event_name] = {
            "chips": len(ev_pairs),
            "standard_iou": ev_eval["standard_iou"],
            "adapted_iou": ev_eval["adapted_iou"],
            "gain": ev_eval["gain"],
            "domain_shift_distance": ev_eval["domain_shift"]["distance"],
        }
    results["events"] = events
    return results


def run_evaluation() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running domain-shift evaluation on {device}...")

    all_results = {}
    for mod in ["s1", "s2", "s1s2"]:
        print(f"\n--- Evaluating Domain Adaptation for Modality: {mod} ---")
        res = evaluate_modality(mod, device=device)
        if res:
            all_results[mod] = res
            b = res["bolivia"]
            t = res["test"]
            print(
                f"{mod.upper()} | Bolivia: {b['standard_iou']:.4f} -> {b['adapted_iou']:.4f} "
                f"(gain: {b['gain']:+.4f}) | Test: {t['standard_iou']:.4f} -> {t['adapted_iou']:.4f}"
            )

    out_file = repo_root() / "experiments" / "domain_shift" / "results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved domain-shift evaluation to {out_file}")
    return all_results


if __name__ == "__main__":
    run_evaluation()
