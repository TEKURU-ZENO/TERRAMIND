"""Leave-one-event-out transfer summary.

Usage: python experiments/transfer/loeo_summary.py [--modalities s1 s1s2]

For each flood event, compares water IoU on that event's official test-split
chips when the event was (a) part of training ("seen": mean over the standard
seeds) and (b) entirely held out ("unseen": leave-one-event-out). Both columns
score the same chips. Bolivia is never in standard training, so its "seen"
column is already an unseen-region number trained on fewer chips.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from statistics import mean, stdev

from terramind.ingestion import sen1floods11 as s1f11
from terramind.training.runs import (
    select_climate_runs,
    select_loco_runs,
    select_loeo_runs,
    select_runs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modalities", nargs="+", default=["s1", "s1s2"])
    args = parser.parse_args()

    for modality in args.modalities:
        seen: dict[str, list[float]] = defaultdict(list)
        for _, report in select_runs(modality).values():
            for split in ("test", "bolivia"):
                for event, m in report["results"].get(split, {}).get("per_event", {}).items():
                    if m["iou"] is not None:
                        seen[event].append(m["iou"])
        unseen: dict[str, list[float]] = defaultdict(list)
        unseen_all: dict[str, list[float]] = defaultdict(list)
        for (event, _), report in select_loeo_runs(modality).items():
            r = report["results"]
            if r.get("holdout_test_chips", {}).get("pooled", {}).get("iou") is not None:
                unseen[event].append(r["holdout_test_chips"]["pooled"]["iou"])
            unseen_all[event].append(r["holdout_all"]["pooled"]["iou"])

        print(f"\n== {modality}: {len(unseen)} of {len(seen)} events held out (LOEO)")
        print(f"{'event':<12}{'seen':>8}{'unseen':>16}{'drop':>8}{'unseen, all chips':>20}")
        drops = []
        for event in sorted(seen):
            s = mean(seen[event])
            if event not in unseen:
                print(f"{event:<12}{s:>8.3f}{'-':>16}{'-':>8}{'-':>20}")
                continue
            u_list = unseen[event]
            u = mean(u_list)
            u_str = f"{u:.3f}" if len(u_list) == 1 else f"{u:.3f}±{stdev(u_list):.3f}({len(u_list)}s)"
            if event != "Bolivia":
                drops.append(s - u)
            print(f"{event:<12}{s:>8.3f}{u_str:>16}{s - u:>8.3f}{mean(unseen_all[event]):>20.3f}")
        if drops:
            print(
                f"mean drop over {len(drops)} events (excluding Bolivia): {mean(drops):.3f}; "
                f"worst {max(drops):.3f}; events that got worse: {sum(d > 0 for d in drops)}"
            )

        # Cross-continent summary
        loco_runs = select_loco_runs(modality)
        if loco_runs:
            print(f"\n== {modality}: Cross-Continent Transfer (LOCO, zero same-continent leakage)")
            print(f"{'continent':<16}{'events':<35}{'seen':>8}{'unseen':>16}{'drop':>8}")
            by_cont = defaultdict(list)
            for (cont, _), rep in loco_runs.items():
                by_cont[cont].append(rep)
            for cont, reps in sorted(by_cont.items()):
                events = s1f11.CONTINENTS.get(cont, [])
                ev_str = ", ".join(events)
                seen_vals = [mean(seen[e]) for e in events if e in seen]
                s = mean(seen_vals) if seen_vals else 0.0
                u_vals = [
                    r["results"]["holdout_test_chips"]["pooled"]["iou"]
                    for r in reps
                    if r["results"].get("holdout_test_chips", {}).get("pooled", {}).get("iou") is not None
                ]
                if u_vals:
                    u = mean(u_vals)
                    u_str = f"{u:.3f}" if len(u_vals) == 1 else f"{u:.3f}±{stdev(u_vals):.3f}"
                    print(f"{cont:<16}{ev_str:<35}{s:>8.3f}{u_str:>16}{s - u:>8.3f}")

        # Unseen-climate summary
        clim_runs = select_climate_runs(modality)
        if clim_runs:
            print(f"\n== {modality}: Unseen-Climate Regime Transfer (LCO)")
            print(f"{'climate':<16}{'events':<45}{'seen':>8}{'unseen':>16}{'drop':>8}")
            by_clim = defaultdict(list)
            for (clim, _), rep in clim_runs.items():
                by_clim[clim].append(rep)
            for clim, reps in sorted(by_clim.items()):
                events = s1f11.CLIMATES.get(clim, [])
                ev_str = ", ".join(events)
                seen_vals = [mean(seen[e]) for e in events if e in seen]
                s = mean(seen_vals) if seen_vals else 0.0
                u_vals = [
                    r["results"]["holdout_test_chips"]["pooled"]["iou"]
                    for r in reps
                    if r["results"].get("holdout_test_chips", {}).get("pooled", {}).get("iou") is not None
                ]
                if u_vals:
                    u = mean(u_vals)
                    u_str = f"{u:.3f}" if len(u_vals) == 1 else f"{u:.3f}±{stdev(u_vals):.3f}"
                    print(f"{clim:<16}{ev_str:<45}{s:>8.3f}{u_str:>16}{s - u:>8.3f}")



if __name__ == "__main__":
    main()
