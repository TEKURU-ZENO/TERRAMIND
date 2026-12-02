"""Evaluate 5-seed domain shift estimation, Blind AdaBN, and Selective AdaBN across modalities."""

from __future__ import annotations

import json
from statistics import mean, stdev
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


def _agg(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def evaluate_modality(modality: str = "s1", device: str = "cpu") -> dict:
    runs = select_runs(modality)
    if not runs:
        return {}

    train_pairs = s1f11.available_pairs("train")
    estimator = DomainShiftEstimator.from_pairs(train_pairs, modality=modality)
    bolivia_pairs = s1f11.available_pairs("bolivia")
    test_pairs = s1f11.available_pairs("test")
    event_names = sorted({s1f11.event_of(p[0].name) for p in test_pairs})

    # Precompute shift distances once per target split/event (independent of model seed)
    bolivia_shift = estimator.compute_shift(bolivia_pairs, modality=modality)
    test_shift = estimator.compute_shift(test_pairs, modality=modality)
    event_shifts = {
        ev: estimator.compute_shift(
            [p for p in test_pairs if s1f11.event_of(p[0].name) == ev], modality=modality
        )
        for ev in event_names
    }

    seed_bolivia: list[dict] = []
    seed_test: list[dict] = []
    seed_events: dict[str, list[dict]] = {ev: [] for ev in event_names}

    for seed, (run_dir, _report) in runs.items():
        model = UNet(in_channels=CHANNELS[modality])
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        model.to(device)

        # Evaluate target splits without redundant estimator recomputation
        b_res = evaluate_domain_adaptation(
            model, bolivia_pairs, device, modality=modality, source_estimator=estimator
        )
        b_res["domain_shift"] = bolivia_shift
        seed_bolivia.append(b_res)

        t_res = evaluate_domain_adaptation(
            model, test_pairs, device, modality=modality, source_estimator=estimator
        )
        t_res["domain_shift"] = test_shift
        seed_test.append(t_res)

        for ev in event_names:
            ev_pairs = [p for p in test_pairs if s1f11.event_of(p[0].name) == ev]
            ev_res = evaluate_domain_adaptation(
                model, ev_pairs, device, modality=modality, source_estimator=estimator
            )
            ev_res["domain_shift"] = event_shifts[ev]
            seed_events[ev].append(ev_res)

    def summarize(rows: list[dict], chips: int, shift_info: dict) -> dict:
        std_ious = [r["standard_iou"] for r in rows]
        blind_ious = [r["blind_adapted_iou"] for r in rows]
        sel_ious = [r["adapted_iou"] for r in rows]
        accepted = sum(1 for r in rows if r["gate"]["accepted"])
        reasons = {}
        for r in rows:
            reasons[r["gate"]["reason"]] = reasons.get(r["gate"]["reason"], 0) + 1
        return {
            "chips": chips,
            "seeds": len(rows),
            "standard_iou": mean(std_ious),
            "standard_std": stdev(std_ious) if len(std_ious) > 1 else None,
            "blind_adapted_iou": mean(blind_ious),
            "blind_gain": mean(blind_ious) - mean(std_ious),
            "adapted_iou": mean(sel_ious),
            "adapted_std": stdev(sel_ious) if len(sel_ious) > 1 else None,
            "gain": mean(sel_ious) - mean(std_ious),
            "accepted_seeds": accepted,
            "gate_reasons": reasons,
            "domain_shift": shift_info,
        }

    events_summary = {}
    for ev in event_names:
        ev_pairs = [p for p in test_pairs if s1f11.event_of(p[0].name) == ev]
        s = summarize(seed_events[ev], len(ev_pairs), event_shifts[ev])
        s["domain_shift_distance"] = event_shifts[ev]["distance"]
        events_summary[ev] = s

    return {
        "modality": modality,
        "seeds": len(runs),
        "source_means": [round(float(x), 4) for x in estimator.source_means],
        "source_stds": [round(float(x), 4) for x in estimator.source_stds],
        "bolivia": summarize(seed_bolivia, len(bolivia_pairs), bolivia_shift),
        "test": summarize(seed_test, len(test_pairs), test_shift),
        "events": events_summary,
    }


def run_evaluation() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running 5-seed Selective AdaBN domain-shift evaluation on {device}...", flush=True)

    all_results = {}
    for mod in ["s1", "s2", "s1s2"]:
        print(f"\n--- Modality: {mod.upper()} ---", flush=True)
        res = evaluate_modality(mod, device=device)
        if res:
            all_results[mod] = res
            b = res["bolivia"]
            t = res["test"]
            print(
                f"{mod.upper()} ({res['seeds']}s) | Bolivia: std={b['standard_iou']:.4f} "
                f"blind={b['blind_adapted_iou']:.4f} ({b['blind_gain']:+.4f}) "
                f"sel={b['adapted_iou']:.4f} ({b['gain']:+.4f}, acc={b['accepted_seeds']}/{b['seeds']})",
                flush=True,
            )
            print(
                f"{mod.upper()} ({res['seeds']}s) | Test:    std={t['standard_iou']:.4f} "
                f"blind={t['blind_adapted_iou']:.4f} ({t['blind_gain']:+.4f}) "
                f"sel={t['adapted_iou']:.4f} ({t['gain']:+.4f}, acc={t['accepted_seeds']}/{t['seeds']})",
                flush=True,
            )

    out_file = repo_root() / "experiments" / "domain_shift" / "results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved domain-shift evaluation to {out_file}", flush=True)
    return all_results


if __name__ == "__main__":
    run_evaluation()
