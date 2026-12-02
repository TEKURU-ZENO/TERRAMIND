# TERRA MIND

Uncertainty-aware, evidence-grounded geospatial decision intelligence.
First research track: **global flood intelligence**.

This repository is an **end-to-end flood-intelligence research prototype**
connecting multimodal flood segmentation, calibration and abstention,
cross-continent and unseen-climate transfer, selective test-time domain
adaptation, hybrid spatial RAG, LangGraph tool-grounded agents (TerraCore),
hydrological forecasting, road-graph inference, simulated response/dispatch RL
(TerraSim), and a Next.js + MapLibre Earth Explorer.

> **Research status:** The codebase is a working research prototype rather than
> an operational production system. All RL/simulation outcomes are simulated on
> benchmark chips, some storage backends (`PostGIS`, `Neo4j`, `MinIO`) await live
> Docker integration verification, and several hypotheses (early fusion over
> optical, RL over planning, GraphSAGE over tabular flood probability) yielded
> informative negative results documented in [docs/results.md](docs/results.md)
> and [paper/draft.md](paper/draft.md). Full specification:
> [docs/specification.md](docs/specification.md).

## What exists

| Piece | Where | Status |
|---|---|---|
| Dataset & licence registry | `configs/datasets.yaml`, `src/terramind/registry.py` | 12 of 17 sources verified upstream; `sen1floods11` marked unverified (no upstream LICENSE) |
| Flood events & geographic splits | `configs/events.yaml` | Sen1Floods11 (11 events, Bolivia unseen holdout, continent/climate metadata); 4 unconfirmed STAC events |
| STAC scene discovery | `src/terramind/ingestion/stac.py` | Sentinel-1/2, Copernicus DEM |
| Sen1Floods11 downloader | `src/terramind/ingestion/sen1floods11.py` | 446 hand-labelled SAR/optical chip pairs across 11 events |
| Flood mapping & fusion | `src/terramind/models/unet.py`, `prithvi.py`, `src/terramind/training/` | S1, S2, early fusion, late fusion, modality dropout, Prithvi-EO-2.0-100M-TL, threshold baselines |
| Geographic & climate transfer | `src/terramind/training/`, `experiments/transfer/` | Leave-one-event-out (3 seeds on Bolivia/Ghana), leave-one-continent-out (LOCO), leave-one-climate-out (LCO) |
| Domain-shift awareness & AdaBN | `src/terramind/models/domain_shift.py`, `experiments/domain_shift/` | Moment-distance estimator + label-free test-time adaptive BatchNorm |
| Uncertainty & calibration | `src/terramind/uncertainty/`, `terramind eval-ensemble` | 5-seed ensembles, temperature scaling, ECE, NLL, Brier, selective coverage error |
| Hydrological & road intelligence | `src/terramind/forecast/`, `src/terramind/roads/` | Open-Meteo GloFAS/ERA5 forecasting (Ridge, GBDT, GRU); OSM + DEM road graphs (MLP, GraphSAGE) |
| Evidence store & hybrid RAG | `src/terramind/evidence/`, `src/terramind/rag/` | Semantic (Qdrant local), spatial (Shapely), temporal, graph (NetworkX), RAG benchmark |
| TerraCore agents | `src/terramind/agents/` (LangGraph) | Tool-grounded QA, critic verification, abstention, optional local Ollama narration, E8/RQ5 eval |
| TerraSim & RL | `src/terramind/sim/` | 16x16 grid flood-response (E7) and costly dispatch (E9); planners, imitation, PPO, MAPPO |
| FastAPI backend | `src/terramind/api/app.py` | Chip overlays, STAC/evidence spatial endpoints, simulation replay, situation reports |
| Earth Explorer | `apps/web/` (Next.js 16 + MapLibre GL) | 2D/3D globe overlays, uncertainty views, Ask TerraCore, Simulate replay, Situation Reports |
| Spatial & graph storage | `src/terramind/storage/`, `docker-compose.yml` | DuckDB spatial store verified; PostGIS, Neo4j, MinIO adapters implemented (Docker integration unverified) |
| Automated validation & paper | `src/terramind/validation/`, `paper/draft.md`, `docs/results.md` | Rule-based RQ verdicts, event-level CIs, protocol checks, 6 generated figures |

## Setup (Windows, Python 3.11)

```bash
py -3.11 -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -e ".[dev]"
```

PyTorch comes from the CUDA 12.8 index (required for RTX 50-series):

```bash
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Usage

```bash
.venv/Scripts/terramind datasets
```

```bash
.venv/Scripts/terramind stac-search chennai-2015 --collection sentinel-2-l2a --max-cloud 40
```

```bash
.venv/Scripts/terramind s1f11-download
```

```bash
.venv/Scripts/terramind train-baseline --epochs 30
```

Train on optical or fused inputs, aggregate seeds, and evaluate the ensemble:

```bash
.venv/Scripts/terramind s1f11-download --s2
```

```bash
.venv/Scripts/terramind train-baseline --modality s1s2 --seed 0
```

```bash
.venv/Scripts/python experiments/baselines/aggregate.py
```

```bash
.venv/Scripts/terramind eval-ensemble --modality s1
```

## Earth Explorer

A map of every benchmark chip with radar/optical imagery, labels, ensemble
predictions, errors and member disagreement, plus scene footprints for the
candidate events. Build the overlays once, then run the API and the web app:

```bash
.venv/Scripts/terramind build-explorer
```

```bash
.venv/Scripts/terramind serve
```

```bash
npm --prefix apps/web run dev
```

Then open http://localhost:3000. The web app proxies `/api` to the Python API
on port 8000.

## Ask TerraCore

Evidence-grounded question answering. Build the evidence corpus, then ask from
the command line or the Ask tab of the explorer:

```bash
.venv/Scripts/terramind build-evidence
```

```bash
.venv/Scripts/terramind ask "How well does the flood model perform in Bolivia?" --trace
```

```bash
.venv/Scripts/terramind rag-benchmark
```

Answers are assembled from stored evidence by fixed rules and checked by a
critic; the system abstains when nothing supports an answer. `--llm` lets a
local Ollama model reword a verified answer.

```bash
.venv/Scripts/terramind agents-eval
```

Runs 49 frozen questions (12 unanswerable) through TerraCore, TerraCore
without its critic, a fixed retrieve-and-answer pipeline, and one local LLM
agent (`--llm-model`, default llama3:8b, served by Ollama; `--no-llm` skips
it), and writes per-question results to
`experiments/baselines/runs/agents-rq5.json`.

## TerraSim (simulated flood response)

A simulated decision problem built on the real chips: three teams move over a
16 x 16 grid of a chip for 48 steps and are rewarded for reaching flooded
cells early. They see the model's prediction, not the labels. The flood extent
and predictions are real; the teams and the reward are invented.

```bash
.venv/Scripts/terramind build-sim --modality s1
```

```bash
.venv/Scripts/terramind sim-train --seed 0
```

```bash
.venv/Scripts/terramind sim-eval --modality s1
```

`sim-eval` compares random, greedy, assignment (Hungarian), lookahead planning,
an oracle that sees the truth, and any trained PPO policies on fixed episodes,
and writes `experiments/sim/runs/e7-<modality>.json`. The Simulate tab of the
explorer replays an episode on a chip.

### Harder task: dispatch with a cost for mistakes

```bash
.venv/Scripts/terramind dispatch-eval
```

```bash
.venv/Scripts/terramind sim-train --task dispatch --waste-cost 0.5 --seed 0
```

In the dispatch task (E9) moving and deploying are separate, a deployment to
a dry cell costs a penalty, and nothing is revealed for free. `dispatch-eval`
compares planners that take the flood map at face value, calibrate the chance
of a dry cell, or also use ensemble disagreement, plus any PPO policies
trained for the same waste cost.

## End-to-end chain

```bash
.venv/Scripts/terramind chain-ablation
```

```bash
.venv/Scripts/terramind report Bolivia_242570
```

`chain-ablation` (E8) measures simulated decision quality as the planner is
given nothing, cruder or better flood maps, or the truth; it needs
`build-sim` for `s1`, `s2` and `s1s2`. `report` runs the whole chain for one
chip (perception, reliability from evidence, simulated response) with evidence
ids on every statement; the chip card in the explorer shows the same report.
Run `build-evidence` after `sim-eval` or `chain-ablation` so their results
can be cited.

Each training run writes `report.json` (config, git commit, per-split and
per-event IoU/F1) under `experiments/baselines/runs/`.

## Validation and paper package

```bash
.venv/Scripts/terramind validate
```

Collects every headline number from run files, adds intervals that resample
flood events, evaluates a verdict for each research question as a rule over
those numbers, and checks the protocol. It writes `docs/results.md`,
`experiments/results.json` and the figures in `paper/figures/`. The paper
draft is `paper/draft.md`; a ten-minute demo script is `docs/demo.md`.

## Clean-checkout reproduction & verification

Trained model weights (`experiments/**/runs/*.pt`) and raw downloaded GeoTIFFs
(`data/raw/`) are gitignored due to storage size and upstream dataset terms
(Sen1Floods11 states no redistribution licence). From a clean checkout:

```bash
# 1. Install Python dependencies (and Next.js packages for Earth Explorer)
.venv/Scripts/python -m pip install -e ".[dev]"
npm --prefix apps/web ci

# 2. Download data & train multi-seed segmentation baselines (S1, S2, S1+S2)
.venv/Scripts/terramind s1f11-download --s2
for mod in s1 s2 s1s2; do
  for seed in 0 1 2 3 4; do
    .venv/Scripts/terramind train-baseline --modality $mod --seed $seed
  done
  .venv/Scripts/terramind eval-ensemble --modality $mod
done

# 3. Run hardened transfer (LOCO/LCO/multi-seed) & domain-shift adaptation
.venv/Scripts/python experiments/transfer/train_hardened.py
.venv/Scripts/python experiments/domain_shift/run_domain_shift.py

# 4. Build Explorer overlays, evidence store, and simulation/agent/fusion tracks
.venv/Scripts/terramind build-explorer
.venv/Scripts/terramind build-evidence
.venv/Scripts/terramind rag-benchmark
.venv/Scripts/terramind build-sim --modality s1
.venv/Scripts/terramind sim-eval --modality s1
.venv/Scripts/terramind dispatch-eval --modality s1
.venv/Scripts/terramind chain-ablation
.venv/Scripts/terramind fusion-eval
.venv/Scripts/terramind agents-eval --split test --no-llm

# 5. Regenerate all tables, protocol checks, JSON summary, and paper figures
.venv/Scripts/terramind validate
```

### Verification checks

```bash
# Python automated test suite
.venv/Scripts/python -m pytest

# Earth Explorer frontend production build
npm --prefix apps/web run build
```

## Layout

```
configs/       dataset registry, flood events, splits
src/terramind/ modular monolith: ingestion, processing, models, training,
               uncertainty, explorer, api, evidence, rag, agents, sim,
               integration, validation
apps/web/      Earth Explorer front end
experiments/   baselines, transfer, simulation runs, results.json
research/      literature notes
paper/         draft and generated figures
docs/          specification, research log, generated results, demo script
tests/
```

Split into services only when a component needs its own compute.

## Rules this repo follows

- No random patch splits. Test regions are geographically unseen (Bolivia for
  Sen1Floods11).
- Metrics are reported per event, not only pooled over pixels.
- Every dataset has a registry entry with source and licence before it is used.
- Simulated outcomes are never reported as observed outcomes.
