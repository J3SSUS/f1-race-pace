# Operations runbook

How to build the images, run the kind cluster and operate the pipeline week after week. The [README](../README.md) has the overview; the decisions are in [`DECISIONS.md`](../DECISIONS.md) and the contracts in [`definition_scope_architecture.md`](definition_scope_architecture.md). Everything runs from the repository root. The continuous integration is described in [`ci.md`](ci.md).

## Contents

- [The DAGs at a glance](#the-dags-at-a-glance)
- [Pipeline images](#pipeline-images)
- [Kubernetes cluster](#kubernetes-cluster): create it, build and load the images, copy the data, Secrets, MLflow migration, Airflow
  - [Daily use](#daily-use)
  - [Weekly routine](#weekly-routine): `prediction` after Saturday, `ground_truth` after the race, `publish`
  - [Training and explain routines](#training-and-explain-routines): cutoff, [refit](#the-refit), [challenger](#the-challenger) and promotion
  - [Rebuild from scratch](#rebuild-from-scratch)

## The DAGs at a glance

None of them has a schedule: you trigger each one by hand from the Airflow UI. Every task is one pod (`KubernetesPodOperator`) of the `data` or the `ml` image.

| DAG | Tasks (in order) | Image | When |
| --- | --- | --- | --- |
| `prediction` | `resolve_race` → `predict` | `data`, `ml` | After Saturday qualifying |
| `ground_truth` | `resolve_race` → `ground_truth` → `metrics` → `drift` | `data`, `data`, `ml`, `ml` | After the race |
| `training` | `choose_models`, `check_cutoff`, `check_refit` → `sample` → `train` (one pod per model) → `evaluate` → `refit` (optional) | `ml` | New races, or a configuration worth the test |
| `explain_champion` | `explain` → `model_card` | `ml` | After a promotion |
| `smoke_pod` | `data_pod`, `ml_pod` | both | To check the cluster, the permissions and the images |

Nothing in these DAGs promotes a model: the `champion` alias changes only with `scripts/promote.py`, by hand.

## Pipeline images

The pipeline steps run from two images built from one Dockerfile (`docker/pipeline/Dockerfile`). The step is the command and the entrypoint is `python`, so the same image runs any of its steps. Both run as a non-root user (uid 1000), and neither holds `.env`, data or secrets.

| Image | Steps | Size |
| --- | --- | --- |
| `f1-pipeline-data:0.1.0` | `ingest`, `load_reference`, `load_features`, `ground_truth`, `next_race` | 537 MB |
| `f1-pipeline-ml:0.1.0` | `sample`, `train`, `evaluate`, `explain`, `model_card`, `predict`, `backtest` | 1.82 GB |

`data` has only `[project].dependencies`; `ml` adds the group `ml` of `pyproject.toml` (scikit-learn, xgboost, lightgbm, catboost, optuna, mlflow, shap, ...). Both install from `uv.lock`, so they match the local environment.

```
docker build -f docker/pipeline/Dockerfile --target data -t f1-pipeline-data:0.1.0 .
docker build -f docker/pipeline/Dockerfile --target ml -t f1-pipeline-ml:0.1.0 .
```

Always pass `--target`: without it Docker builds the last stage, and a later stage added to the Dockerfile would end up under the wrong tag.

> **Legacy:** the `docker run` checks of this section were written for the compose MLflow. MLflow now lives in the cluster, so a step that needs it runs as a pod with `k8s/run-step.sh` (see below); the two `docker run` examples only apply if you start the old compose stack again.

What a container needs is the same one a pod will need in kind:

| What | Where | `docker run` |
| --- | --- | --- |
| Raw and split Parquets | `/app/data` | `-v "$(pwd)/data:/app/data"` |
| `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` | environment | `--env-file .env` |
| `MLFLOW_TRACKING_URI` (`ml` only) | environment | `-e MLFLOW_TRACKING_URI=http://mlflow:5000` |

The `.env` has `MLFLOW_TRACKING_URI=http://localhost:5001`, which only works from the host; inside a container `-e` overrides it with the service name, reached through the compose network (`docker-kubernetes-ml_default`, named after this folder; `docker network ls` shows it). Start the stack first with `docker compose up -d`.

Checks, with the stack running:

```
# data: rewrite the ground truth of one race already on disk (same values; only dag_run_id changes)
docker run --rm --network docker-kubernetes-ml_default -v "$(pwd)/data:/app/data" --env-file .env \
  f1-pipeline-data:0.1.0 scripts/ground_truth.py --year 2026 --round 20

# ml: load the current champion the way `predict` does (reads MLflow and Supabase, writes nothing); prints e.g. `4 ridge Pipeline`
docker run --rm --network docker-kubernetes-ml_default --env-file .env -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  f1-pipeline-ml:0.1.0 -c "import sys, xgboost, lightgbm, catboost; sys.path.insert(0, 'src'); from training.explain import load_champion; c = load_champion(); print(c.model_version_id, c.algorithm, type(c.model).__name__)"
```

The champion is loaded with `load_champion` (`runs:/<run>/model`), not with `models:/f1-race-pace@champion`: that URI does not resolve for this registry, not even from the host. `sys.path.insert` is needed because the stored model pickles classes from `src/training/`; the scripts do the same.

Steps that write outside `/app/data` (`explain` writes `site/charts/`, `model_card` writes `MODEL_CARD.md`) lose those files when the container ends. In the cluster the DAG `explain_champion` writes them inside `/app/data/outputs/` and `k8s/fetch-outputs.sh` brings them back (see the training and explain routines below).

## Kubernetes cluster

A single-node kind cluster `f1` (namespace `f1`) runs PostgreSQL, MLflow and Airflow 3.x. The pipeline steps run as pods that mount the Parquets from a shared volume. Everything is plain manifests applied with `kubectl apply -k k8s`, except Airflow, which is the official Helm chart (pinned, `k8s/airflow/values.yaml`).

Needs Docker Desktop with at least 10 GB of memory (`docker info --format '{{.MemTotal}}'`), plus `kind`, `kubectl` and `helm`. All the commands run from the repository root. Versions are pinned in `k8s/kind-config.yaml` (node image) and `k8s/airflow/values.yaml` (chart 1.22.0, Airflow 3.2.2).

**1. Create the cluster and the namespace**

```
kind create cluster --name f1 --config k8s/kind-config.yaml
kubectl apply -k k8s            # namespace, volumes, PostgreSQL, MLflow, pod permissions, DAGs
```

PostgreSQL and MLflow stay waiting until the Secrets of step 4 exist; they start by themselves afterwards.

**2. Build the images and load them into the node.** The node has its own image store, so every image is loaded with `kind load`. The pods use fixed tags and `imagePullPolicy: IfNotPresent`: after rebuilding an image **load it again**, or the pods keep running the old one with no warning.

```
docker build -f docker/pipeline/Dockerfile --target data -t f1-pipeline-data:0.1.0 .
docker build -f docker/pipeline/Dockerfile --target ml -t f1-pipeline-ml:0.1.0 .
docker build -t f1-mlflow:3.17.1 docker/mlflow
kind load docker-image f1-pipeline-data:0.1.0 --name f1
kind load docker-image f1-pipeline-ml:0.1.0 --name f1
kind load docker-image f1-mlflow:3.17.1 --name f1
```

**3. Copy the Parquets once** (the cluster owns them afterwards; the host `data/` stays as the source to copy again):

```
kubectl apply -f k8s/data-loader.yaml
kubectl wait -n f1 --for=condition=Ready pod/data-loader
kubectl cp data/. f1/data-loader:/app/data
kubectl delete -f k8s/data-loader.yaml
```

**4. Create the Secrets** from the host `.env` (it reads `.env`, never writes a value to a file; an existing Secret is left untouched, so the random Airflow passwords are generated once):

```
k8s/create-secrets.sh
```

It creates `supabase` (URL and service key), `postgres` (the MLflow database variables plus the Airflow database and admin passwords) and `airflow-metadata` (the connection string of the Airflow database). The anon key never enters the cluster.

**5. Migrate MLflow from docker-compose** (once; it copies the database and the artifacts, so the `champion` alias and the run ids that Supabase points to keep existing; the compose volumes are only read and stay as a backup):

```
docker compose up -d mlflow-db      # only the database; the compose MLflow server must stay stopped
k8s/migrate-from-compose.sh         # refuses to run over a cluster database that already has runs, unless --force
docker compose stop mlflow-db
```

**6. Install Airflow** (the node downloads the `apache/airflow` image, over 1 GB):

```
helm install airflow apache-airflow/airflow --version 1.22.0 -n f1 -f k8s/airflow/values.yaml --timeout 10m
```

### Daily use

```
# a pipeline step as a pod: logs streamed, pod deleted, exit code of the container
k8s/run-step.sh data scripts/ground_truth.py --year 2026 --round 20
k8s/run-step.sh ml scripts/promote.py --help

kubectl port-forward -n f1 svc/mlflow 5001:5000                 # MLflow UI at http://localhost:5001
kubectl port-forward -n f1 svc/airflow-api-server 8080:8080     # Airflow UI at http://localhost:8080, user `admin`
kubectl get secret postgres -n f1 -o jsonpath='{.data.AIRFLOW_ADMIN_PASSWORD}' | base64 --decode | pbcopy   # admin password to the clipboard

kubectl apply -k k8s                # after changing a DAG in dags/: a changed file is read in about a minute, a new file can take about five; no restart
kubectl exec -n f1 airflow-scheduler-0 -c scheduler -- airflow dags list                # the DAGs Airflow has loaded
kubectl exec -n f1 airflow-scheduler-0 -c scheduler -- airflow dags list-import-errors  # `No data found` when every DAG file imports
k8s/fetch-outputs.sh                # after `explain_champion`: copies the charts and the model card from the cluster volume to site/charts/ and MODEL_CARD.md (never commits)
helm upgrade airflow apache-airflow/airflow --version 1.22.0 -n f1 -f k8s/airflow/values.yaml --timeout 10m   # after changing k8s/airflow/values.yaml (restarts the Airflow pods)
```

The DAG `smoke_pod` (trigger it from the UI) launches one pod of each image and is the quick check that the cluster, the permissions and the images work.

### Weekly routine

The DAGs `prediction` and `ground_truth` have no schedule: trigger them by hand from the Airflow UI.

| When | Do | Params |
| --- | --- | --- |
| After Saturday qualifying (`Q` published by OpenF1, about 30 minutes after it ends) | Trigger `prediction` | leave `year` and `round` empty: it resolves the next race |
| After the race (about 30 minutes after it ends) | Trigger `ground_truth` | leave `year` and `round` empty: it resolves the last race held |
| Then | `uv run python scripts/publish.py` by hand | |

Both DAGs start with `resolve_race` (pod of the `data` image running `scripts/next_race.py`, which prints the race as JSON) and then the step itself, which takes `year` and `round` from it. `ground_truth` has a third task, `metrics` (the `ml` image, `scripts/walk_forward_metrics.py`), that recomputes the `walk_forward` metrics of that year for every model version with predictions; if it fails the ground truth is already stored. A fourth task, `drift` (the `ml` image, `scripts/drift_report.py`), makes the Evidently drift report of the champion once 5 races are waiting after its last report; it only says whether the retraining rule holds (MAE up 15% or 3+ drifted features) and never starts a retraining. By hand: `k8s/run-step.sh ml scripts/drift_report.py --year 2026`. To run for another race, give **both** `year` and `round`; one alone fails in `resolve_race`. Both DAGs have no retries: a failed task with a `STOPPED:` line in its log means something has to change first. A live OpenF1 session blocks the schedule too (trigger again 30 minutes after it ends). `prediction` predicts with the champion and, if there is one, the challenger (below); a model that already predicted the race is skipped, and the DAG stops on purpose only when no model has anything to write (a prediction is never replaced).

`next` is the first race of the year whose race session has not started, so after the lights go out on Sunday `prediction` points to the following round. To predict a race that already started, trigger it with its `year` and `round`; the prediction is stored as late (`is_late`).

The same resolution by hand, as pods:

```
k8s/run-step.sh data scripts/next_race.py --which next    # the race `prediction` would run for
k8s/run-step.sh data scripts/next_race.py --which last    # the race `ground_truth` would run for
k8s/run-step.sh data scripts/next_race.py --which next --year 2026 --round 20   # checks that the race exists
```

### Training and explain routines

The DAGs `training` and `explain_champion` have no schedule: trigger them by hand from the Airflow UI.

| When | Do | Params |
| --- | --- | --- |
| To try one or two models | Trigger `training` | `models` = comma-separated config keys, e.g. `ridge,elasticnet`: it samples, trains only those and skips `evaluate` (about 5 minutes for those two) |
| New races, or a new configuration worth the test | Trigger `training` | `models` empty: the six models in series and then `evaluate` (about 18 minutes) |
| A retraining as of a race (walk-forward) | Trigger `training` | `cutoff` = `YYYY-R`, e.g. `2026-10` (the races through that round); empty uses the range of `config/training.json`. Combine with `models` to check it quickly |
| A retraining whose newest races must enter the model | Trigger `training` | `cutoff` = `YYYY-R`, `models` empty and `refit` on: the full training with the cutoff, and then `refit` trains the candidate and the baseline again on **every** race up to the cutoff (about 18 minutes for the training, plus the refit); the refit candidate becomes the **challenger** (below) |
| The candidate is worth it | `uv run python scripts/promote.py <model_version_id>` by hand | the version of `f1-race-pace` that `evaluate` picked (MLflow UI); needs the MLflow port-forward above |
| After promoting | Trigger `explain_champion`, then `k8s/fetch-outputs.sh` | no params |
| Then | Review `git diff` and commit `site/charts/` and `MODEL_CARD.md` by hand | |

`training` has these tasks: `choose_models`, `check_cutoff` and `check_refit` (they check the names in `models`, the format of `cutoff` and the combination of `refit` before anything runs, so a wrong key, a badly written cutoff or an invalid `refit` fails at once), `sample_arguments` and `sample` (a new sampling run, the thread of the training; with a `cutoff` it uses the races through that round), `train` (one pod per model, one at a time; the first one also runs the baseline and the floor) and, only when `models` is empty, `evaluate`. Every run starts with its own sampling run, and `evaluate` scores the test once for it, so every full run is one use of the test: run it when there are new races or a configuration worth it, and use `models` for everything else. The DAG never promotes: the `champion` alias changes only with `scripts/promote.py`. There are no retries: a failed task with a `STOPPED:` line means something has to change first, and a live OpenF1 session blocks `sample` (trigger again 30 minutes after it ends).

`explain_champion` runs `explain` and then `model_card` on the current champion, and writes the charts and the card in `/app/data/outputs/` of the cluster volume (`explain` also upserts `shap_values`). `k8s/fetch-outputs.sh` replaces `site/charts/` and `MODEL_CARD.md` in the repository with them, refuses if there is nothing on the volume yet, and never commits.

The `cutoff` is `YYYY-R` (year and round, e.g. `2026-10`) and it is checked twice: `check_cutoff` rejects a bad format in seconds, and `sample` stops with `STOPPED:` if that round does not exist or has not been held yet (it would otherwise train on everything held). It is the same option as `scripts/sample.py --cutoff`. Every run still has its own sampling run and promotes nothing. Two things to keep in mind: the split is still 80/20 by race over the races up to the cutoff, so with a cutoff in the middle of 2026 **no 2026 race is in the train** (the most recent 20% is test; that is what the `refit` below is for); and the test MAE of two runs with different cutoffs cannot be compared, because their tests are different races.

#### The refit

The param `refit` (off by default) is for a retraining only: it needs a filled `cutoff` and an empty `models`, otherwise `check_refit` fails before anything is downloaded; a first training is never refit. After `evaluate`, the task `refit` (`scripts/refit.py <sampling_run_id>`) clones the pipelines that `train` logged, the candidate that `evaluate` chose and the baseline, and fits them again on the valid rows of **every race of the sampling run, train and test**, so the newest races (the 2026 regulations) enter the model. There is no Optuna: the hyperparameters are the ones this run's tuning found. What it leaves:

- Two MLflow runs, `refit-<candidate>` and `refit-baseline`, tagged `step = refit` and `refit_of` (the run each was cloned from), and two new versions of `f1-race-pace` with a `model_versions` row each, whose `trained_through_race_id` is the cutoff race. They are told apart from the versions that `train` makes by that tag and that race, since the table has no flag.
- No `metrics` rows: any number on rows the model trained on would mislead. Their evaluation is the forward one, on races after the cutoff that no compared model saw (SPEC 24), never the test of a sampling run.
- Nothing promotes. The `champion` alias and `champion_history` change only with `scripts/promote.py`. The one alias a refit sets is `challenger`, on the candidate (below).

The test is a gate: `refit` stops with `STOPPED:`, writes nothing and exits 1 if the sampling run has no cutoff, if there is no finished `evaluate` run (the test is used once to report and only then becomes training data), or if the candidate's test MAE is not lower than the baseline's. A stopped refit is a result, not a failure of the DAG: the recipe did not beat the baseline on the most recent races. It is safe to run again: a finished refit of the same sampling run is reused. To run it by hand on a sampling run already evaluated:

```
k8s/run-step.sh ml scripts/refit.py <sampling_run_id>
```

#### The challenger

(SPEC 24). The life of a model is: the champion predicts; a retraining with `refit` leaves a refit candidate; `refit` gives it the MLflow alias `challenger`; from then on the `prediction` DAG predicts every race with both, each under its own `model_version_id`; when the challenger is promoted only the champion predicts. There is one challenger at a time: a new refit moves the alias, and the old version keeps its predictions and metrics but stops predicting. The shadow (`is_shadow`) is only a mark in the registry and never predicts. The page shows only the champion.

- The challenger predicts only the races **after** its cutoff (`trained_through_race_id`), because it trained on the earlier ones; for the others the line says `skipped (race at or before its cutoff)`. "Already predicted" is asked per model, so a challenger set after a race was predicted catches up with the backtest below.
- The champion is stored first. If the challenger cannot predict (another feature set, no baseline of its kind, a NaN), the champion stays stored and the task fails with `STOPPED: challenger ... failed: ...`; trigger the DAG again once it is fixed and only what is missing is written.
- Each version is scored in `metrics` (`split = 'walk_forward'`) with its own baseline: a refit version with the baseline of its refit, any other with the baseline of its sampling run. The DAG `ground_truth` does it after each race; by hand: `k8s/run-step.sh ml scripts/walk_forward_metrics.py --year 2026`.

To look at it: the MLflow UI (`f1-race-pace`, aliases `champion` and `challenger`), or in Supabase:

```
select year, round, driver, model_version_id, predicted_pace_delta_pct, actual_pace_delta_pct, abs_error
from prediction_results where year = 2026 and round = 20 order by driver, model_version_id;

select model_version_id, race_id, metric_name, value from metrics
where split = 'walk_forward' and race_id is null order by model_version_id, metric_name;
```

By hand, in this order (the `ml` image must have this code, see the rule below):

```
k8s/run-step.sh ml scripts/refit.py <sampling_run_id>     # on a refit already made: sets the alias `challenger` (prints `(reused)`)
k8s/run-step.sh ml scripts/backtest.py --year 2026         # predicts the races after the challenger's cutoff and recomputes the metrics
```

`prediction_results` is public, so the challenger's rows are readable with the anon key; the page ignores them. Before publishing after a change in `docs/site/site.js`, rebuild `site/` (`uv run python scripts/build_site.py`, or `scripts/publish.py`): GitHub Pages serves the committed `site/`.

After changing a script in `src/` or `scripts/` (or `docs/model_card_notes.md`, which the `ml` image bakes in), rebuild the `ml` image, load it again with `kind load docker-image f1-pipeline-ml:0.1.0 --name f1` and run `docker image prune`; the pods keep running the old image otherwise.

### Rebuild from scratch

```
helm uninstall airflow -n f1
kind delete cluster --name f1
```

`kind delete cluster` **loses the volumes**: the Parquets, the MLflow runs created after the migration and the Airflow history. The host `data/` and the compose volumes `docker-kubernetes-ml_mlflow_db` and `docker-kubernetes-ml_mlflow_artifacts` are the only copies that survive, so do not delete them. The Docker Desktop disk is shared with the node: the `ml` image exists twice (Docker and the node), and a full disk shows up as pods that never start or as databases that crash with `No space left on device`.
