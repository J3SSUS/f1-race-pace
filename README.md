# F1 race pace MLOps

[![CI](https://github.com/J3SSUS/f1-race-pace/actions/workflows/ci.yml/badge.svg)](https://github.com/J3SSUS/f1-race-pace/actions/workflows/ci.yml)
[![Images](https://github.com/J3SSUS/f1-race-pace/actions/workflows/images.yml/badge.svg)](https://github.com/J3SSUS/f1-race-pace/actions/workflows/images.yml)
[![Deploy page](https://github.com/J3SSUS/f1-race-pace/actions/workflows/pages.yml/badge.svg)](https://github.com/J3SSUS/f1-race-pace/actions/workflows/pages.yml)
[![Live page](https://img.shields.io/badge/live%20page-GitHub%20Pages-2f6feb)](https://j3ssus.github.io/f1-race-pace/)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)

After Saturday qualifying, predict how fast each Formula 1 driver will be in Sunday's race, and publish the result on a free static page. An end-to-end MLOps project: ingestion, features, six models with a qualifying baseline, a model registry with a champion and a challenger, drift monitoring, Airflow on Kubernetes, and CI. Everything is open source and runs on one machine at zero cost.

**[See the live page](https://j3ssus.github.io/f1-race-pace/)** · [Model card](MODEL_CARD.md) · [Architecture](#architecture) · [Operations runbook](docs/operations.md)

## What it does

The target, `race_pace_delta_pct`, is the driver's median clean-lap time against the field's median in the same race, in percent: negative means faster than the field, positive means slower. Because it is measured inside one race, the circuit stops mattering.

```
race_pace_delta_pct = (median clean lap of the driver / median clean lap of the field - 1) * 100
```

A row is one driver in one race with the data available **up to the end of Saturday**. Sunday data is never a feature, and that rule is enforced by tests, not by convention. The 15 features come from qualifying, practice, recent form, the circuit and the weather.

## Results

The champion (version 4, Ridge) is scored once on a chronological test split: 259 valid rows of 14 races, against the qualifying baseline (a linear regression on the qualifying gap). The brackets are 95% bootstrap intervals over races.

| Metric | Champion (Ridge) | Qualifying baseline |
| --- | --- | --- |
| MAE (lower is better) | **0.429** [0.362, 0.507] | 0.554 [0.482, 0.641] |
| RMSE (lower is better) | **0.553** [0.469, 0.648] | 0.688 [0.604, 0.775] |
| R² | **0.500** [0.355, 0.616] | 0.227 [0.030, 0.372] |
| Pairwise accuracy | **0.759** [0.709, 0.804] | 0.740 [0.700, 0.781] |

The model beats the baseline by about 23% in MAE. The biggest signals are the qualifying position, the recent pace of the driver and of the team. The [model card](MODEL_CARD.md) has the importance and SHAP values, the errors by segment and the full comparison of the six models.

## Architecture

![Architecture of the project](diagrams/architecture.svg)

Follow the numbers in the diagram:

1. **You** trigger the Airflow DAGs from its UI. None has a schedule: `prediction` after Saturday qualifying, `ground_truth` after the race, `training` and `explain_champion` when needed.
2. **Ingestion**: pods read [OpenF1](https://openf1.org) (free, from 2023) and write the raw sessions to local Parquet on the cluster volume.
3. **Features and results** go to Supabase: features in long format, predictions, ground truth, metrics, SHAP values and drift reports. Training reads its features from Supabase.
4. **Training** logs runs, datasets and models in MLflow (on PostgreSQL). Every task is one pod of the `data` or the `ml` image.
5. **Promotion** is a local script (`scripts/promote.py`) that moves the `champion` alias. It never runs in CI.
6. **Publishing**: `scripts/publish.py` rebuilds the static page from Supabase, and you commit and push it.
7. **GitHub Actions** run the tests and the image builds on every push, deploy the page on `main`, and keep the Supabase project awake. There are no secrets in GitHub.
8. **The page** is static: the browser reads Supabase with the public anon key (read-only RLS) and falls back to `snapshot.json` if the project is paused.

## The life of a model

![The life of a model](diagrams/model_lifecycle.svg)

One champion predicts at a time. Every five races a drift report (Evidently) says whether the retraining rule holds, and it only reports: the retraining is manual. A retraining with a cutoff and a `refit` produces the **challenger**, which predicts the same races as the champion. If its mean MAE over the last five races is at most 0.98 times the champion's, and not worse in three of the five, `promote.py --auto` promotes it and the old champion is marked as the **shadow** (a registry mark, it never predicts). The test split is used once, to report, and only then enters the refit.

## Tech stack

| Layer | Tools |
| --- | --- |
| Data | OpenF1 API, Parquet, Pandas, Pandera schemas |
| Models | scikit-learn (Ridge, ElasticNet, Random Forest), XGBoost, LightGBM, CatBoost, Optuna with temporal cross-validation, SHAP |
| Tracking and registry | MLflow 3 (runs, datasets, model registry with `champion` and `challenger` aliases) |
| Orchestration | Airflow 3 with `KubernetesPodOperator` on a [kind](https://kind.sigs.k8s.io) cluster; the Airflow Helm chart is the only chart |
| Storage | Supabase (PostgreSQL with RLS), PostgreSQL for MLflow and Airflow |
| Monitoring | Evidently (data drift and MAE change) |
| Packaging | Docker (two images from one Dockerfile), uv, Python 3.12 |
| CI/CD | GitHub Actions: ruff, pytest, Node tests, image builds, Pages deploy, Supabase keep-alive |
| Page | Jinja2 templates, vanilla JavaScript, GitHub Pages |

## Key design decisions

Every decision is one line in [`DECISIONS.md`](DECISIONS.md), recorded before the code that depends on it. The ones that shape the project:

- **No leakage.** Only data up to Saturday is a feature; the target function has a single implementation, tested against synthetic races whose values are derived by hand.
- **Honest evaluation.** A chronological 80/20 split by race, model selection with temporal cross-validation inside train, a qualifying baseline that always runs, and a test split that is touched once.
- **Walk-forward retraining.** The 2026 regulations changed the cars, so 2026 is a walk-forward backtest: a refit model proves itself forward, on races no compared model saw, before it can be promoted.
- **Promotion is local and explicit.** Training and evaluation never promote, and CI cannot reach MLflow or the service key.
- **Zero cost and no secrets in GitHub.** The Supabase service key lives in `.env` or a Kubernetes Secret; the page and the keep-alive only use the public anon key.
- **Two small images.** `data` has no model libraries (537 MB), `ml` has them (1.8 GB); a smoke test checks the split on every build.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and, to run the page tests, Node 24.

```
uv sync                        # Python 3.12 environment from uv.lock
cp .env.example .env           # then fill in the values
uv run pytest -n auto          # 1351 tests (drop -n auto to run them in series)
node --test tests/site/js/*.test.mjs
uv run ruff check src scripts tests dags && uv run ruff format --check src scripts tests dags
```

The tests need no `.env`, no data and no network: they use synthetic races and an in-memory Supabase fake.

To run the pipeline you also need a Supabase project (run the files of `supabase/migrations/` in order in its SQL editor and copy the URL, the anon key and the service key into `.env`; the service key never goes in the repository) and the kind cluster. The full steps, the weekly routine and the training routines are in the [operations runbook](docs/operations.md).

## Project status

The core and the extras are implemented and merged: ingestion, features, the six models, the registry, the five Airflow DAGs, the static page, the local Kubernetes stack, the final refit, the challenger and the automatic promotion, Evidently drift reports and CI. Open: one live race check of the prediction flow (the pipeline has run as a backtest over 2026) and the optional FastAPI extra. The work was done spec by spec, and each spec is in [`specs/`](specs).

## Documentation

| Document | What it holds |
| --- | --- |
| [`docs/definition_scope_architecture.md`](docs/definition_scope_architecture.md) | Scope, frozen contracts, features, architecture and phases |
| [`docs/data_model.md`](docs/data_model.md) | Supabase tables, RLS and the entity-relationship diagram |
| [`docs/operations.md`](docs/operations.md) | Images, the kind cluster, the weekly routine, training, refit and the challenger |
| [`docs/ci.md`](docs/ci.md) | The four GitHub Actions workflows and why each one exists |
| [`docs/eda_summary.md`](docs/eda_summary.md) | The exploratory analysis behind the features |
| [`MODEL_CARD.md`](MODEL_CARD.md) | What the champion predicts, how well, and where it fails |
| [`DECISIONS.md`](DECISIONS.md) | Every decision, one line each; the single source |
| [`specs/`](specs) | One spec per step of the build, with its acceptance criteria |

## Repository layout

```
src/          code root: features, ingestion, training, live (prediction, ground truth, backtest),
              monitoring (drift), publishing, sitegen, common
scripts/      the steps that the pods and you run: ingest, sample, train, evaluate, refit, explain,
              predict, backtest, ground_truth, drift_report, promote, publish, ...
dags/         the Airflow DAGs and the pod helper
config/       training.json (data range, cutoff, split, CV, Optuna, models) and the feature catalog
tests/        pytest suites per package, and the Node tests of the page (tests/site/js)
site/         the committed static page that GitHub Pages serves
docs/         scope, data model, runbook, CI, EDA, the Jinja2 sources of the page
diagrams/     architecture and model lifecycle (SVG with dark mode), ERD (erd.dot)
supabase/     migrations
docker/       the pipeline Dockerfile (two targets) and the MLflow image
k8s/          kind cluster, PostgreSQL, MLflow, Airflow values and the scripts that drive them
specs/        the numbered specs
.github/      workflows
```

## Notes

This is a personal learning project. It is not a betting tool and it is not tuned for one.
