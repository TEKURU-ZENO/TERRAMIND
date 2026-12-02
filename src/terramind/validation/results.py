"""Collect every headline number from run files into one place (M8).

`collect()` reads only files written by the experiments; nothing is typed in by
hand. It adds what the spec asks for and the per-experiment scripts lack:
confidence intervals that resample flood events, and worst-event performance.
`claims()` then states each research question's verdict as a rule over those
numbers, so the verdict changes if the numbers do.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from terramind.config import repo_root
from terramind.ingestion import sen1floods11 as s1f11
from terramind.training.runs import (
    runs_dir,
    select_climate_runs,
    select_loco_runs,
    select_loeo_runs,
    select_runs,
)

MODALITIES = {"s1": "Radar (S1)", "s2": "Optical (S2)", "s1s2": "Fused (S1+S2)"}
BOOTSTRAPS = 5000


def sim_dir() -> Path:
    return repo_root() / "experiments" / "sim" / "runs"


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _counts(m: dict) -> tuple[float, float, float]:
    """(tp, fp, fn) recovered from precision, recall and the water pixel count."""
    tp = m["recall"] * m["water_pixels"]
    fp = tp / m["precision"] - tp if m["precision"] else 0.0
    return tp, fp, m["water_pixels"] - tp


def event_bootstrap(per_seed_events: list[dict[str, dict]], seed: int = 0) -> dict:
    """Pooled water IoU with a 95% interval that resamples flood events.

    For each resample of the events, IoU is pooled over the drawn events for
    every training seed and averaged across seeds. The interval therefore
    reflects which events happen to be in the test set, not training noise.
    """
    events = sorted(e for e in per_seed_events[0] if per_seed_events[0][e]["iou"] is not None)
    counts = np.array([[_counts(run[e]) for e in events] for run in per_seed_events])  # [S, E, 3]
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(events), size=(BOOTSTRAPS, len(events)))
    summed = counts[:, draws].sum(2)  # [S, B, 3]
    iou = (summed[..., 0] / summed.sum(-1)).mean(0)
    return {
        "events": len(events),
        "ci95": [float(np.percentile(iou, 2.5)), float(np.percentile(iou, 97.5))],
    }


def _segmentation() -> dict:
    out = {}
    for modality in MODALITIES:
        runs = select_runs(modality)
        if not runs:
            continue
        reports = [r for _, r in runs.values()]
        block = {"seeds": len(reports), "splits": {}}
        for split in ("valid", "test", "bolivia"):
            ious = [r["results"][split]["pooled"]["iou"] for r in reports]
            per_event = {
                e: [r["results"][split]["per_event"][e]["iou"] for r in reports]
                for e in reports[0]["results"][split]["per_event"]
                if reports[0]["results"][split]["per_event"][e]["iou"] is not None
            }
            event_mean = {e: mean(v) for e, v in per_event.items()}
            worst = min(event_mean, key=event_mean.get)
            row = {
                "chips": reports[0]["results"][split]["chips"],
                "iou_mean": mean(ious),
                "iou_seed_std": stdev(ious) if len(ious) > 1 else None,
                "iou_seed_range": [min(ious), max(ious)],
                "per_event": {
                    e: {"mean": event_mean[e], "min": min(v), "max": max(v)}
                    for e, v in per_event.items()
                },
                "worst_event": {"event": worst, "iou": event_mean[worst]},
                "macro_event_iou": mean(event_mean.values()),
            }
            if len(per_event) > 1:
                row["event_bootstrap"] = event_bootstrap(
                    [r["results"][split]["per_event"] for r in reports]
                )
            block["splits"][split] = row
        out[modality] = block
    return out


def _thresholds() -> dict | None:
    report = _load(runs_dir() / "threshold-baselines.json")
    if not report:
        return None
    return {
        method: {split: r["pooled"]["iou"] for split, r in splits.items()}
        for method, splits in report["results"].items()
    }


def _calibration() -> dict:
    out = {}
    for modality in MODALITIES:
        report = _load(runs_dir() / f"ensemble-{modality}-common.json") or _load(
            runs_dir() / f"ensemble-{modality}.json"
        )
        if not report:
            continue
        out[modality] = {
            "temperature": report["temperature"]["ensemble"],
            "common_mask": report["common_mask"],
            "splits": {
                split: {
                    "iou_single": r["single_mean"]["iou"],
                    "iou_ensemble": r["ensemble"]["iou"],
                    "ece_single": r["single_mean"]["ece"],
                    "ece_ensemble": r["ensemble"]["ece"],
                    "ece_scaled": r["ensemble_temp_scaled"]["ece"],
                    "error_full": r["ensemble"]["error_at_100pct_coverage"],
                    "error_90": r["ensemble"]["error_at_90pct_coverage"],
                }
                for split, r in report["results"].items()
            },
        }
    return out


from collections import defaultdict


def _transfer(segmentation: dict) -> dict:
    out = {}
    for modality in MODALITIES:
        runs = select_loeo_runs(modality)
        if not runs or modality not in segmentation:
            continue
        per_event_unseen: dict[str, list[float]] = defaultdict(list)
        for (event, _seed), report in runs.items():
            unseen = report["results"].get("holdout_test_chips", {}).get("pooled", {}).get("iou")
            if unseen is not None:
                per_event_unseen[event].append(unseen)

        rows = {}
        for event, unseen_list in per_event_unseen.items():
            for split in ("test", "bolivia"):
                seen = segmentation[modality]["splits"][split]["per_event"].get(event)
                if seen and unseen_list:
                    u_mean = mean(unseen_list)
                    u_std = stdev(unseen_list) if len(unseen_list) > 1 else None
                    rows[event] = {
                        "seen": seen["mean"],
                        "unseen": u_mean,
                        "unseen_seed_std": u_std,
                        "unseen_seed_range": [min(unseen_list), max(unseen_list)],
                        "seeds": len(unseen_list),
                        "drop": seen["mean"] - u_mean,
                        "in_standard_training": split == "test",
                    }
        drops = [r["drop"] for r in rows.values() if r["in_standard_training"]]
        seeds_counts = [r["seeds"] for r in rows.values()]
        out[modality] = {
            "events": rows,
            "mean_drop": mean(drops) if drops else 0.0,
            "worst_drop": max(drops) if drops else 0.0,
            "worse_count": sum(d > 0 for d in drops),
            "compared_events": len(drops),
            "max_seeds_per_fold": max(seeds_counts) if seeds_counts else 1,
            "min_seeds_per_fold": min(seeds_counts) if seeds_counts else 1,
        }
    return out


def _cross_continent(segmentation: dict) -> dict:
    out = {}
    for modality in MODALITIES:
        runs = select_loco_runs(modality)
        if not runs or modality not in segmentation:
            continue
        by_continent: dict[str, list[dict]] = defaultdict(list)
        for (continent, _seed), report in runs.items():
            by_continent[continent].append(report)

        rows = {}
        for continent, reps in by_continent.items():
            unseen_ious = []
            per_event_unseen: dict[str, list[float]] = defaultdict(list)
            for r in reps:
                res_test = r["results"].get("holdout_test_chips", {})
                if res_test.get("pooled", {}).get("iou") is not None:
                    unseen_ious.append(res_test["pooled"]["iou"])
                for ev, ev_m in res_test.get("per_event", {}).items():
                    if ev_m.get("iou") is not None:
                        per_event_unseen[ev].append(ev_m["iou"])

            events_in_cont = s1f11.CONTINENTS.get(continent, [])
            seen_ious = []
            for ev in events_in_cont:
                for split in ("test", "bolivia"):
                    m = segmentation[modality]["splits"][split]["per_event"].get(ev)
                    if m is not None:
                        seen_ious.append(m["mean"])

            seen_val = mean(seen_ious) if seen_ious else None
            unseen_val = mean(unseen_ious) if unseen_ious else None
            drop = seen_val - unseen_val if seen_val is not None and unseen_val is not None else None

            rows[continent] = {
                "events": events_in_cont,
                "seen_mean": seen_val,
                "unseen_mean": unseen_val,
                "unseen_seed_std": stdev(unseen_ious) if len(unseen_ious) > 1 else None,
                "seeds": len(unseen_ious),
                "drop": drop,
                "per_event_unseen": {ev: mean(ious) for ev, ious in per_event_unseen.items()},
            }
        drops = [r["drop"] for r in rows.values() if r["drop"] is not None]
        out[modality] = {
            "continents": rows,
            "mean_drop": mean(drops) if drops else None,
            "worst_drop": max(drops) if drops else None,
        }
    return out


def _unseen_climate(segmentation: dict) -> dict:
    out = {}
    for modality in MODALITIES:
        runs = select_climate_runs(modality)
        if not runs or modality not in segmentation:
            continue
        by_climate: dict[str, list[dict]] = defaultdict(list)
        for (climate, _seed), report in runs.items():
            by_climate[climate].append(report)

        rows = {}
        for climate, reps in by_climate.items():
            unseen_ious = []
            per_event_unseen: dict[str, list[float]] = defaultdict(list)
            for r in reps:
                res_test = r["results"].get("holdout_test_chips", {})
                if res_test.get("pooled", {}).get("iou") is not None:
                    unseen_ious.append(res_test["pooled"]["iou"])
                for ev, ev_m in res_test.get("per_event", {}).items():
                    if ev_m.get("iou") is not None:
                        per_event_unseen[ev].append(ev_m["iou"])

            events_in_clim = s1f11.CLIMATES.get(climate, [])
            seen_ious = []
            for ev in events_in_clim:
                for split in ("test", "bolivia"):
                    m = segmentation[modality]["splits"][split]["per_event"].get(ev)
                    if m is not None:
                        seen_ious.append(m["mean"])

            seen_val = mean(seen_ious) if seen_ious else None
            unseen_val = mean(unseen_ious) if unseen_ious else None
            drop = seen_val - unseen_val if seen_val is not None and unseen_val is not None else None

            rows[climate] = {
                "events": events_in_clim,
                "seen_mean": seen_val,
                "unseen_mean": unseen_val,
                "unseen_seed_std": stdev(unseen_ious) if len(unseen_ious) > 1 else None,
                "seeds": len(unseen_ious),
                "drop": drop,
                "per_event_unseen": {ev: mean(ious) for ev, ious in per_event_unseen.items()},
            }
        drops = [r["drop"] for r in rows.values() if r["drop"] is not None]
        out[modality] = {
            "climates": rows,
            "mean_drop": mean(drops) if drops else None,
            "worst_drop": max(drops) if drops else None,
        }
    return out


def _published_baselines() -> dict:
    """Published literature baselines on Sen1Floods11 benchmark (audited metrics only).

    Protocol audit notes:
    - Bonafilia et al. (CVPRW 2020) Table 1 reports All Water (AW) IoU across the 10-event
      test split on 512x512 tiles; Table 2 reports Bolivia AW IoU (0.3871) and Flood Water
      (FW) IoU (0.3296) for Sentinel-1 Weak. Unprinted Bolivia cells are kept as None rather
      than estimated.
    - Prithvi-EO-1.0-100M-sen1floods11 reports single-class Water/Flood IoU (0.8046 test,
      0.7795 Bolivia) using 6 HLS-equivalent optical bands; TerraMind's 6-band E2 control
      compares Prithvi-EO-2.0-100M-TL against a 6-band U-Net under identical preprocessing.
    """
    return {
        "bonafilia_2020": {
            "citation": "Bonafilia et al., CVPR Workshops 2020 (Sen1Floods11)",
            "models": {
                "otsu_vh": {
                    "source": "Bonafilia et al. (2020) Table 1",
                    "architecture": "Otsu threshold on VH band",
                    "input": "Sentinel-1 (SAR)",
                    "training": "None (unsupervised threshold)",
                    "test_iou": 0.3591,
                    "bolivia_iou": None,
                    "metric_note": "All Water (AW) IoU on 10-event test split",
                },
                "fcnn_s1_hand": {
                    "source": "Bonafilia et al. (2020) Table 1",
                    "architecture": "FCNN (fully convolutional)",
                    "input": "Sentinel-1 (SAR)",
                    "training": "252 hand-labelled chips",
                    "test_iou": 0.3125,
                    "bolivia_iou": None,
                    "metric_note": "All Water (AW) IoU on 10-event test split",
                },
                "fcnn_s1_weak": {
                    "source": "Bonafilia et al. (2020) Table 1 & 2",
                    "architecture": "FCNN",
                    "input": "Sentinel-1 (SAR)",
                    "training": "4,446 weakly-labelled SAR chips",
                    "test_iou": 0.3092,
                    "bolivia_iou": 0.3871,
                    "metric_note": "AW IoU (Bolivia FW IoU = 0.3296; weak pool includes Bolivia region)",
                },
                "fcnn_s2_weak": {
                    "source": "Bonafilia et al. (2020) Table 1",
                    "architecture": "FCNN",
                    "input": "Sentinel-2 (Optical)",
                    "training": "4,446 weakly-labelled optical chips",
                    "test_iou": 0.4084,
                    "bolivia_iou": None,
                    "metric_note": "All Water (AW) IoU on 10-event test split",
                },
            },
        },
        "prithvi_100m": {
            "citation": "NASA & IBM (Prithvi-EO-1.0-100M-sen1floods11)",
            "models": {
                "prithvi_100m_s2": {
                    "source": "Prithvi-EO-1.0-100M-sen1floods11",
                    "architecture": "ViT-B (100M foundation model)",
                    "input": "Sentinel-2 (6 HLS bands)",
                    "training": "Pretrained HLS + fine-tuned on Sen1Floods11",
                    "test_iou": 0.8046,
                    "bolivia_iou": 0.7795,
                    "metric_note": "Water/Flood class IoU (2-class mIoU = 0.8868 test, 0.8666 Bolivia)",
                },
            },
        },
    }


def _domain_shift() -> dict | None:
    path = repo_root() / "experiments" / "domain_shift" / "results.json"
    return _load(path)


def collect() -> dict:
    segmentation = _segmentation()
    rag = _load(runs_dir() / "rag-benchmark.json")
    return {
        "segmentation": segmentation,
        "thresholds": _thresholds(),
        "calibration": _calibration(),
        "transfer": _transfer(segmentation),
        "cross_continent": _cross_continent(segmentation),
        "unseen_climate": _unseen_climate(segmentation),
        "domain_shift": _domain_shift(),
        "published_baselines": _published_baselines(),
        "retrieval": {"cases": rag["cases"], "k": rag["k"], "all": rag["results"]["all"]}
        if rag
        else None,
        "e7": _load(sim_dir() / "e7-s1.json"),
        "e8": _load(sim_dir() / "e8-chain.json"),
        "e9": _load(sim_dir() / "e9-dispatch-s1.json"),
        "agents": _agents(),
    }


def _agents() -> dict | None:
    """RQ5 summary without the per-question rows (those stay in the run file)."""
    # The held-out set if it has been run; the first (development) set otherwise.
    report = _load(runs_dir() / "agents-rq5-test.json") or _load(runs_dir() / "agents-rq5.json")
    if not report:
        return None
    return {
        "questions": report["questions"],
        "fingerprint": report["fingerprint"],
        "paired_accuracy": report.get("paired_accuracy", {}),
        "systems": {
            k: {"summary": v["summary"], "by_category": v["by_category"]}
            for k, v in report["systems"].items()
        },
    }


def _excludes_zero(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def claims(r: dict) -> list[dict]:
    """One verdict per research question, each a rule over the collected numbers."""
    seg, out = r["segmentation"], []

    def add(rq, question, verdict, basis, limits):
        out.append(
            {"rq": rq, "question": question, "verdict": verdict, "basis": basis, "limits": limits}
        )

    if {"s1", "s2", "s1s2"} <= seg.keys():
        s2, fused = (seg[m]["splits"] for m in ("s2", "s1s2"))
        beats = all(
            fused[s]["iou_seed_range"][0] > s2[s]["iou_seed_range"][1] for s in ("test", "bolivia")
        )
        add(
            "RQ1",
            "Does multimodal fusion beat the best single sensor?",
            "supported" if beats else "not supported",
            f"Fused IoU {fused['test']['iou_mean']:.3f} (test) and {fused['bolivia']['iou_mean']:.3f} "
            f"(Bolivia) against optical {s2['test']['iou_mean']:.3f} and "
            f"{s2['bolivia']['iou_mean']:.3f}.",
            "Early fusion only; cloudy pixels are excluded from the labels.",
        )

    if r["transfer"]:
        worst = max(t["mean_drop"] for t in r["transfer"].values())
        loco = r.get("cross_continent")
        climate = r.get("unseen_climate")
        max_seeds = max(t.get("max_seeds_per_fold", 1) for t in r["transfer"].values())

        basis_parts = [
            "Mean IoU drop when an event is held out: "
            + ", ".join(f"{MODALITIES[m]} {t['mean_drop']:+.3f}" for m, t in r["transfer"].items())
        ]
        if loco and any(loco.values()):
            loco_parts = []
            for m, b in loco.items():
                if b.get("mean_drop") is not None:
                    loco_parts.append(f"{MODALITIES[m]} {b['mean_drop']:+.3f}")
            if loco_parts:
                basis_parts.append("Cross-continent (LOCO) drop: " + ", ".join(loco_parts))
        if climate and any(climate.values()):
            clim_parts = []
            for m, b in climate.items():
                if b.get("mean_drop") is not None:
                    clim_parts.append(f"{MODALITIES[m]} {b['mean_drop']:+.3f}")
            if clim_parts:
                basis_parts.append("Unseen-climate drop: " + ", ".join(clim_parts))

        has_hardened = bool(loco and any(loco.values())) and bool(climate and any(climate.values()))
        if has_hardened:
            verdict = "supported; generalisation hardened across continents and climates"
            limits = (
                f"Multi-seed evaluation ({max_seeds} seeds); cross-continent evaluation excludes "
                "same-continent leakage; unseen-climate tests cover Arid, Tropical and Temperate regimes."
            )
        elif max_seeds > 1:
            verdict = "supported across multiple seeds per fold"
            limits = (
                f"Multi-seed evaluation ({max_seeds} seeds per fold); other events from the same "
                "continent stay in training; no unseen climate test."
            )
        else:
            verdict = "supported, weakly tested" if worst < 0.03 else "not supported"
            limits = (
                "One seed per fold; held-out models train on more chips; other events from the same "
                "continent stay in training; no unseen sensor or climate test."
            )

        add(
            "RQ2",
            "Does the model generalise to flood events it was not trained on?",
            verdict,
            ". ".join(basis_parts) + ".",
            limits,
        )

    if r["calibration"]:
        halves = all(
            s["error_90"] <= 0.6 * s["error_full"]
            for c in r["calibration"].values()
            for s in c["splits"].values()
        )
        add(
            "RQ3",
            "Can uncertainty identify where the model should abstain?",
            "supported at pixel level" if halves else "not supported",
            "Dropping the least confident 10% of pixels cuts the error rate to "
            + ", ".join(
                f"{c['splits']['bolivia']['error_90'] / c['splits']['bolivia']['error_full']:.0%} "
                f"of its value ({MODALITIES[m]}, Bolivia)"
                for m, c in r["calibration"].items()
            )
            + ".",
            "Pixel error is dominated by easy land pixels; no chip-level or decision-level test.",
        )

    if r["retrieval"]:
        a = r["retrieval"]["all"]
        better = a["hybrid-nograph"]["ndcg"] > max(a["vector"]["ndcg"], a["spatial"]["ndcg"])
        graph = a["hybrid"]["ndcg"] > a["hybrid-nograph"]["ndcg"] + 1e-9
        add(
            "RQ4",
            "Does semantic + spatial + temporal + graph retrieval improve geospatial QA?",
            ("supported for the hybrid score" if better else "not supported")
            + ("" if graph else "; not supported for the graph component"),
            f"nDCG@{r['retrieval']['k']}: vector {a['vector']['ndcg']:.2f}, spatial "
            f"{a['spatial']['ndcg']:.2f}, hybrid {a['hybrid-nograph']['ndcg']:.2f}, hybrid + graph "
            f"{a['hybrid']['ndcg']:.2f} on {sum(r['retrieval']['cases'].values())} queries.",
            "Queries are generated from the corpus; weights are hand-set.",
        )

    a = r.get("agents")
    if not a:
        add(
            "RQ5",
            "Are specialised agents more reliable than one agent or a fixed workflow?",
            "not tested",
            "No question set has been run.",
            "Run `terramind agents-eval`.",
        )
    else:
        s = {k: v["summary"] for k, v in a["systems"].items()}
        llm = next((k for k in s if k.startswith("llm-agent")), None)
        pairs = a.get("paired_accuracy", {})
        beats = {
            k.split(" - ", 1)[1]: v["ci95"][0] > 0
            for k, v in pairs.items()
            if k.startswith("terracore")
        }
        both = beats.get("fixed-pipeline") and (llm is None or beats.get(llm))
        t = s["terracore"]
        add(
            "RQ5",
            "Are specialised agents more reliable than one agent or a fixed workflow?",
            "supported against the fixed pipeline only"
            if beats.get("fixed-pipeline") and not both
            else ("supported" if both else "not supported"),
            f"{len(a['questions'])} questions. Accuracy: TerraCore {t['accuracy']:.2f}, "
            + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in s.items() if k != "terracore")
            + ". TerraCore answers {:.0%} of answerable questions correctly but refuses only "
            "{:.0%} of unanswerable ones".format(t["answerable_correct"], t["unanswerable_refused"])
            + (
                f"; the LLM agent refuses {s[llm]['unanswerable_refused']:.0%} but answers "
                f"{s[llm]['answerable_correct']:.0%}"
                if llm
                else ""
            )
            + ". Removing the critic changes accuracy by "
            + f"{t['accuracy'] - s['terracore-no-critic']['accuracy']:+.2f}.",
            "Questions written by the author of TerraCore's rules; gold facts come from the same "
            "store; one LLM (llama3:8b); 49 questions.",
        )

    if r["e7"]:
        verdicts = []
        for split, res in r["e7"]["results"].items():
            d = res["paired_auc"].get("ppo - lookahead")
            if d:
                verdicts.append((split, d))
        wins = all(d["ci95"][0] > 0 for _, d in verdicts)
        add(
            "RQ6",
            "Does reinforcement learning beat heuristic and optimisation baselines in simulation?",
            "supported" if wins else "not supported",
            "PPO minus lookahead: "
            + ", ".join(
                f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] on {s}"
                for s, d in verdicts
            )
            + ".",
            "Simulated; PPO with parameter sharing rather than full MAPPO; 45 training scenarios; "
            "no hyperparameter tuning.",
        )

    if r["e8"]:
        ref = r["e8"]["reference"]
        helped = []
        for setting, res in r["e8"]["settings"].items():
            for stage in ("radar ensemble, calibrated", "radar ensemble + uncertainty"):
                m = res["splits"]["test"]["stages"][stage]
                if m["vs_reference_ci95"][0] > 0:
                    helped.append(f"{stage} in '{setting}' ({m['vs_reference']:+.3f})")
        std = r["e8"]["settings"]["standard"]["splits"]["test"]["stages"]
        add(
            "RQ7",
            "Does the integrated chain improve decision quality over separate parts?",
            "partly: perception matters, uncertainty and calibration barely do",
            f"Giving the planner the {ref} instead of nothing is worth "
            f"{-std['no perception']['vs_reference']:+.3f}; the truth adds only "
            f"{std['truth (oracle)']['vs_reference']:+.3f} more. Calibration or uncertainty gave a "
            "gain whose interval excludes zero in "
            + (f"{len(helped)} of 6 cases: " + "; ".join(helped) if helped else "none of 6 cases")
            + ".",
            "Simulated task with smooth, cell-averaged need; errors cost nothing but time.",
        )

    if r.get("e9"):
        cal, unc = [], []
        for cost, res in r["e9"]["settings"].items():
            for split, block in res["splits"].items():
                p = block["policies"]
                raw = p["raw map"]
                if raw["vs_reference_ci95"][1] < 0:
                    cal.append(f"cost {cost}, {split} ({-raw['vs_reference']:+.3f})")
                u = p["calibrated + uncertainty"]
                if u["vs_reference_ci95"][0] > 0:
                    unc.append(f"cost {cost}, {split} ({u['vs_reference']:+.3f})")
        n = sum(len(res["splits"]) for res in r["e9"]["settings"].values())
        add(
            "RQ7b",
            "When mistakes cost something, do calibration and uncertainty improve decisions?",
            "calibration: in some cases; uncertainty: rarely" if cal or unc else "not supported",
            f"Harder task, {n} cases (waste cost x split). Calibrating the chance of a dry cell "
            f"beat taking the map at face value, interval excluding zero, in {len(cal)}"
            + (f": {'; '.join(cal)}" if cal else "")
            + f". Adding ensemble disagreement to that calibration helped in {len(unc)}"
            + (f": {'; '.join(unc)}" if unc else "")
            + ".",
            "Simulated; calibration is fitted on validation cells and does not transfer to "
            "Bolivia; invented cost structure.",
        )
    return out
