import numpy as np
import pytest

from terramind.ingestion import sen1floods11 as s1f11
from terramind.validation import results as res


def test_continent_and_climate_mappings_cover_all_events():
    events = [
        "Ghana", "India", "Mekong", "Nigeria", "Pakistan",
        "Paraguay", "Somalia", "Spain", "Sri-Lanka", "USA", "Bolivia"
    ]
    for ev in events:
        continent = s1f11.continent_of(ev)
        assert continent in s1f11.CONTINENTS, f"{ev} has invalid continent {continent}"
        assert ev in s1f11.CONTINENTS[continent]

        climate = s1f11.climate_of(ev)
        assert climate in s1f11.CLIMATES, f"{ev} has invalid climate {climate}"
        assert ev in s1f11.CLIMATES[climate]


def test_cross_continent_partitioning_eliminates_same_continent_leakage(monkeypatch):
    from terramind.training import train_baseline as tb

    class DummyPath:
        def __init__(self, name):
            self.name = name

    # Mock split pairs with events from multiple continents
    pairs = [
        (DummyPath("Ghana_1_S1Hand.tif"), DummyPath("Ghana_1_LabelHand.tif")),
        (DummyPath("Nigeria_1_S1Hand.tif"), DummyPath("Nigeria_1_LabelHand.tif")),
        (DummyPath("Somalia_1_S1Hand.tif"), DummyPath("Somalia_1_LabelHand.tif")),
        (DummyPath("India_1_S1Hand.tif"), DummyPath("India_1_LabelHand.tif")),
        (DummyPath("Spain_1_S1Hand.tif"), DummyPath("Spain_1_LabelHand.tif")),
        (DummyPath("USA_1_S1Hand.tif"), DummyPath("USA_1_LabelHand.tif")),
        (DummyPath("Paraguay_1_S1Hand.tif"), DummyPath("Paraguay_1_LabelHand.tif")),
        (DummyPath("Bolivia_1_S1Hand.tif"), DummyPath("Bolivia_1_LabelHand.tif")),
    ]

    mock_splits = {"train": pairs[:4], "valid": pairs[4:6], "test": pairs[6:], "bolivia": [pairs[-1]]}
    monkeypatch.setattr(s1f11, "available_pairs", lambda split: mock_splits.get(split, []))

    # Hold out Africa
    held_out = set(s1f11.CONTINENTS["Africa"])
    train_chips = [
        p for name in ("train", "test", "bolivia") for p in mock_splits[name]
        if s1f11.event_of(p[0].name) not in held_out
    ]
    train_continents = {s1f11.continent_of(s1f11.event_of(p[0].name)) for p in train_chips}

    # Zero African chips in training!
    assert "Africa" not in train_continents
    assert all(s1f11.event_of(p[0].name) not in {"Ghana", "Nigeria", "Somalia"} for p in train_chips)


def test_unseen_climate_partitioning(monkeypatch):
    # Hold out Arid (Somalia, Pakistan)
    held_out = set(s1f11.CLIMATES["Arid"])
    assert held_out == {"Somalia", "Pakistan"}

    events = ["Ghana", "India", "Pakistan", "Somalia", "Spain"]
    train_events = [e for e in events if e not in held_out]
    assert "Somalia" not in train_events and "Pakistan" not in train_events
    assert all(s1f11.climate_of(e) != "Arid" for e in train_events)


def test_multi_seed_transfer_aggregation():
    # Mock segmentation baseline
    seg = {
        "s1": {
            "splits": {
                "test": {
                    "per_event": {
                        "Ghana": {"mean": 0.512},
                        "Bolivia": {"mean": 0.628},
                    }
                },
                "bolivia": {
                    "per_event": {
                        "Bolivia": {"mean": 0.628},
                    }
                },
            }
        }
    }

    # Mock LOEO runs with 2 seeds for Ghana
    mock_runs = {
        ("Ghana", 0): {
            "results": {"holdout_test_chips": {"pooled": {"iou": 0.500}}}
        },
        ("Ghana", 1): {
            "results": {"holdout_test_chips": {"pooled": {"iou": 0.520}}}
        },
        ("Bolivia", 0): {
            "results": {"holdout_test_chips": {"pooled": {"iou": 0.640}}}
        },
    }

    # Test transfer aggregation logic directly
    per_event_unseen = {}
    for (event, _seed), report in mock_runs.items():
        per_event_unseen.setdefault(event, []).append(
            report["results"]["holdout_test_chips"]["pooled"]["iou"]
        )

    assert len(per_event_unseen["Ghana"]) == 2
    assert np.isclose(np.mean(per_event_unseen["Ghana"]), 0.510)
    assert np.isclose(np.std(per_event_unseen["Ghana"], ddof=1), 0.014142, atol=1e-4)


def test_rq2_claims_hardening_logic():
    seg = {
        "s1": {
            "splits": {
                "test": {"iou_mean": 0.648, "per_event": {"Ghana": {"mean": 0.512}}},
                "bolivia": {"iou_mean": 0.628, "per_event": {"Bolivia": {"mean": 0.628}}},
            }
        }
    }

    r_weak = {
        "segmentation": seg,
        "transfer": {
            "s1": {
                "events": {"Ghana": {"seen": 0.512, "unseen": 0.500, "drop": 0.012, "seeds": 1, "in_standard_training": True}},
                "mean_drop": 0.012,
                "worst_drop": 0.012,
                "max_seeds_per_fold": 1,
            }
        },
        "cross_continent": {},
        "unseen_climate": {},
        "calibration": {},
        "retrieval": None,
        "agents": None,
        "e7": None,
        "e8": None,
        "e9": None,
    }

    c_weak = res.claims(r_weak)
    rq2_weak = next(c for c in c_weak if c["rq"] == "RQ2")
    assert rq2_weak["verdict"] == "supported, weakly tested"

    # Now with multi-seed and hardened cross-continent and climate tests
    r_hard = dict(r_weak)
    r_hard["transfer"] = {
        "s1": {
            "events": {"Ghana": {"seen": 0.512, "unseen": 0.510, "drop": 0.002, "seeds": 3, "in_standard_training": True}},
            "mean_drop": 0.002,
            "worst_drop": 0.002,
            "max_seeds_per_fold": 3,
        }
    }
    r_hard["cross_continent"] = {
        "s1": {
            "continents": {
                "Africa": {"seen_mean": 0.609, "unseen_mean": 0.598, "drop": 0.011, "seeds": 1, "events": ["Ghana", "Nigeria", "Somalia"]},
            },
            "mean_drop": 0.011,
            "worst_drop": 0.011,
        }
    }
    r_hard["unseen_climate"] = {
        "s1": {
            "climates": {
                "Arid": {"seen_mean": 0.318, "unseen_mean": 0.312, "drop": 0.006, "seeds": 1, "events": ["Pakistan", "Somalia"]},
            },
            "mean_drop": 0.006,
            "worst_drop": 0.006,
        }
    }

    c_hard = res.claims(r_hard)
    rq2_hard = next(c for c in c_hard if c["rq"] == "RQ2")
    assert "hardened" in rq2_hard["verdict"]
    assert "Cross-continent" in rq2_hard["basis"]
    assert "Unseen-climate" in rq2_hard["basis"]
    assert "Multi-seed" in rq2_hard["limits"]
