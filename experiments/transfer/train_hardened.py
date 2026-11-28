"""Train cross-continent (LOCO), unseen-climate (LCO), and multi-seed transfer folds.

This hardens the generalisation claim by:
1. Eliminating same-continent leakage (e.g. Africa held out, Asia held out, South America held out).
2. Testing unseen-climate transfer (Arid flood regime held out, Temperate regime held out).
3. Strengthening weak tests with multiple seeds per fold (seeds 0, 1, 2).
"""

from __future__ import annotations

import time
from terramind.training import train_baseline as tb


def main() -> None:
    t_start = time.time()
    print("=== Training Hardened Generalisation Folds ===")

    # 1. Cross-Continent (LOCO) runs
    continents = ["Africa", "Asia", "South America"]
    for cont in continents:
        print(f"\n--- Cross-Continent Holdout: {cont} (seed 0) ---")
        t0 = time.time()
        out = tb.run(
            epochs=30,
            batch_size=8,
            modality="s1",
            holdout_continent=cont,
            seed=0,
        )
        print(f"Finished {cont} in {time.time() - t0:.1f}s -> {out}")

    # 2. Unseen-Climate runs
    climates = ["Arid", "Temperate"]
    for clim in climates:
        print(f"\n--- Unseen-Climate Holdout: {clim} (seed 0) ---")
        t0 = time.time()
        out = tb.run(
            epochs=30,
            batch_size=8,
            modality="s1",
            holdout_climate=clim,
            seed=0,
        )
        print(f"Finished {clim} in {time.time() - t0:.1f}s -> {out}")

    # 3. Multi-seed LOEO folds
    multi_seed_events = [("Bolivia", 1), ("Bolivia", 2), ("Ghana", 1), ("Ghana", 2)]
    for event, seed in multi_seed_events:
        print(f"\n--- Multi-Seed LOEO: {event} (seed {seed}) ---")
        t0 = time.time()
        out = tb.run(
            epochs=30,
            batch_size=8,
            modality="s1",
            holdout_event=event,
            seed=seed,
        )
        print(f"Finished {event} seed {seed} in {time.time() - t0:.1f}s -> {out}")

    total = time.time() - t_start
    print(f"\nAll hardened generalisation runs completed in {total / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
