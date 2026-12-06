# ALVEOVIA: phenotype-aware digital lung twin and deposited-dose routing

Code for the article

> A. Basu and K. R. Samal K., "ALVEOVIA: A Phenotype-Aware Digital Lung Twin for Deposited-Dose-Minimizing Multi-Modal Route Selection in Polluted Urban Road Networks," *IEEE Access*, 2026.

ALVEOVIA scores urban routes by the PM2.5 mass a traveller deposits in the lungs rather than by the concentration along the road. It chains:

1. hourly CAMS fields corrected against regulatory monitors;
2. Gaussian line-source downscaling on OpenStreetMap roads;
3. mode-specific breathing and cabin factors;
4. ICRP-66 deposition with kinetic hygroscopic growth;
5. a lung twin that is updated from home spirometry with an ensemble Kalman filter.

The input data and every raw output behind the tables and figures are in the data archive `alveovia-data-v1.0.0.zip`, attached to the v1.0.0 release of this repository: **https://github.com/AbhradeepBasu42069/alveovia/releases/tag/v1.0.0**

## Contents

| Path | What it is |
|---|---|
| `backend/pneuma/` | The service: FastAPI app, field ingestion, downscaling, deposition physics, lung twin, data assimilation |
| `backend/tests/` | Regression tests of the physics core (the verification table of Section IV-B) |
| `backend/data/` | Bias-correction coefficients and the two road caches used by the service |
| `frontend/` | React + Leaflet client |
| `scripts/run_paper_experiments.py` | Corridor, mode, archetype and phenotype scenarios |
| `scripts/revision/` | Validation, network study, sensitivity, assimilation and the other analyses of the revised article |

## Installation

Python 3.11 or 3.12 and, for the client, Node.js 18 or later.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements-analysis.txt
```

`backend/requirements-lite.txt` is enough for the service alone. `backend/requirements.txt` adds the optional machine-learning stack of the `pneuma/ml/` modules, which the article does not use.

## Running the service

```bash
cd backend
python -m uvicorn pneuma.api.main:app --host 127.0.0.1 --port 8000
```

Then, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The client opens at http://localhost:5173, and the API documentation is at http://127.0.0.1:8000/docs.

The spirometry assimilation of Section III-H is served at `POST /api/v1/twin/assimilate`.

Optional keys (TomTom flow display, NASA FIRMS fire alerts) go in `backend/.env`; see `backend/.env.example`. No key is needed for any result in the article.

## Reproducing the article

Download `alveovia-data-v1.0.0.zip` from the [v1.0.0 release](https://github.com/AbhradeepBasu42069/alveovia/releases/tag/v1.0.0) and extract it into the repository root. It adds `data_revision/` and `docs/`. All scripts read and write paths relative to the repository root.

| Article element | Command | Output |
|---|---|---|
| Physics-core verification (Section IV-B) | `pytest backend/tests` | test report |
| Vectorized kernel against the service (Section IV-B) | `python scripts/revision/validate_kernel.py` | console |
| Monitor validation and bias correction (Sections III-C, V-A; validation table and figure) | `python scripts/revision/fit_bias_correction.py` | `docs/revision/monitor_validation.json`, `backend/data/cams_bias_correction.json` |
| Lifetime seeds with and without the floor | `python scripts/revision/lifetime_floor.py` | `docs/revision/lifetime_floor.json` |
| Road caches and routing graphs (Section IV-A) | `python scripts/revision/networks.py build` | `data_revision/roads/`, `data_revision/graphs/` |
| Network fields per day-hour (Section V-C) | `python scripts/revision/routing_fields.py <city> <variant>` | `data_revision/fields/` |
| Network route study (Section V-C) | `python scripts/revision/routing_study.py <city> <mode> <variant>` | `data_revision/routing/` |
| Network tables | `python scripts/revision/aggregate_routing.py` | `docs/revision/network_study.json` |
| Sensitivity and uncertainty (Section V-E) | `python scripts/revision/sensitivity.py <city> two_wheeler` | `docs/revision/sensitivity_<city>_two_wheeler.json` |
| Identical-twin assimilation test (Section III-H) | `python scripts/revision/da_identical_twin.py day` | `docs/revision/da_identical_twin.json` |
| Inflammation lag and index response to detours (Sections IV-B, V-G) | `python scripts/revision/index_analysis.py` | `docs/revision/index_analysis.json` |
| Corridor, mode, archetype and phenotype scenarios, latency (Sections IV-C, V-D, V-F, V-G) | `python scripts/revision/run_harness_archived.py revised` | `docs/revision/paper_experiments_revised.json` |
| Values quoted from the scenarios | `python scripts/revision/paper_values.py docs/revision/paper_experiments_revised.json` | console |
| Destination sensitivity of the Delhi corridor (Section V-D) | `python scripts/revision/destination_perturbation.py`, `python scripts/revision/destination_ring_graph.py` | `docs/revision/destination_*.json` |
| Figures of the revision | `python scripts/revision/revision_figures.py` | `docs/figures/revision/*.png` |

Arguments:
- `<city>` is `delhi` or `vellore`.
- `<mode>` is `two_wheeler`, `auto` or `walking`.
- `<variant>` is one of:
  - `revised`: the article's model;
  - `raw`: raw CAMS;
  - `rawfloor`: raw CAMS with the submitted hourly floors;
  - `floor`: corrected field with floors;
  - `nores`: residential streets removed from the line sources.

`run_harness_archived.py` also accepts `floor` and `submitted`.

The study inputs can be rebuilt from their public sources:

| Data | Command | Source |
|---|---|---|
| OpenStreetMap ways | `python scripts/revision/fetch_osm.py` | Overpass API |
| CAMS fields and meteorology | `python scripts/revision/fetch_regional.py 2025-12-01 2026-11-30` | Open-Meteo archive |
| CPCB monitor series | `python scripts/revision/fetch_monitors.py 2025-12-01 2026-11-30` | OpenAQ archive |

These sources change over time, so the copies in the release data archive are the ones the article used.

Run times on a consumer laptop:
- `routing_fields.py` and `routing_study.py`: tens of minutes per city and variant;
- the scenario harness: about 2 to 25 minutes;
- everything else: under a few minutes.

## Limitations

The burden indices (LBI, CBI, RRI) are illustrative summaries, not validated clinical or risk scores. The software is a research prototype and not a medical device. See Section VI of the article.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Data archive:** see the README inside it. OpenStreetMap-derived files are under ODbL 1.0, the authors' outputs under CC BY 4.0, and third-party series keep their original terms.

## Citation

See `CITATION.cff`. Please cite the article and this repository.

## Contact

Abhradeep Basu, School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India (abhradeep.basu2023@vitstudent.ac.in).
