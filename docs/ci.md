# Continuous integration

Four GitHub Actions workflows live in `.github/workflows/`. None of them uses a repository secret, logs into a registry or reaches MLflow, Airflow, the cluster or the Supabase service key: the model is promoted by a local script (`scripts/promote.py`), never by CI. The decisions behind them are in [`DECISIONS.md`](../DECISIONS.md) (SPEC 28, 2026-11-26 to 2026-11-29) and the spec is `specs/28-github-actions-ci-and-keep-alive.md`.

## The workflows

| Workflow | File | Runs on | What it does | Time |
| --- | --- | --- | --- | --- |
| **CI** | `ci.yml` | every push to any branch, and by hand | `ruff check` and `ruff format --check` on `src scripts tests dags`, `pytest -n auto` (the 121 slow tests stay local) and the Node tests of the page | about 3 min 30 s |
| **Images** | `images.yml` | a push that changes `docker/**`, `pyproject.toml`, `uv.lock`, `.dockerignore`, `docs/model_card.md.j2`, `docs/model_card_notes.md` or the workflow, and by hand | builds the `data` and `ml` images of `docker/pipeline/Dockerfile` for `linux/amd64`, loads them into the runner and imports their libraries inside them; nothing is pushed | about 3 min (`data` 1 min 10 s, `ml` 3 min, the first run with no layer cache) |
| **Deploy page** | `pages.yml` | a push to `main` that changes `site/**`, and by hand | uploads the committed `site/` folder to GitHub Pages | seconds |
| **Supabase keep-alive** | `supabase-keepalive.yml` | every Monday 06:00 UTC, and by hand | reads one row of `races` with the anon key; fails unless the answer is HTTP 200 with one row; then re-enables its own workflow | about 8 s |

`CI` and `Images` cancel an older run of the same branch when a new push arrives. There is no `pull_request` trigger: the branches live in this repository, so the push already shows its result on the pull request and each commit would otherwise run twice.

## Why each one exists

- **CI** keeps the suite honest on a clean clone: no `.env`, no `data/`, no `site/charts/explain.json` (ignored on purpose, it carries MLflow run ids, so the Node test that reads it is skipped with a message). The tests never touch the network: an autouse fixture in `tests/live/conftest.py` fails any test that reaches the real OpenF1, because a test that depends on the network also depends on the race calendar (OpenF1 blocks access during a live session). `pytest-xdist` is in the `dev` group only; a plain `uv run pytest` stays serial.
- **Images** catches a broken Dockerfile or `uv.lock`, and an import that fails inside the image: a build can pass and the import fail without `libgomp`. The `data` smoke test also checks that `mlflow` and `sklearn` are **not** importable there, which is what keeps that image small. Only `amd64` is built (the platform of the runner); the pods of kind run `arm64`, which your own `docker build` before `kind load` covers.
- **Supabase keep-alive** stops the free project from pausing after 7 days without activity. GitHub switches off scheduled workflows after 60 days without activity in a repository and this project is idle from December to March, so every run re-enables its own workflow through the API (`actions: write` for that workflow only).

## Repository variables, not secrets

The keep-alive needs two **Variables** (Settings, Secrets and variables, Actions, Variables):

| Name | Value |
| --- | --- |
| `SUPABASE_URL` | the project URL |
| `SUPABASE_ANON_KEY` | the **anon** key |

The anon key is public by design: the page ships it and RLS is read-only. The service key never goes to GitHub, and no Secret exists. `gh variable list` prints the values, so use `gh variable list --json name` when you only want to check that they exist.

## Run it by hand

```
gh workflow run supabase-keepalive.yml --ref main     # only offered for a workflow on the default branch
gh workflow run ci.yml --ref <branch>
gh run list --limit 5
gh run watch <run-id>
```

To check the keep-alive request outside GitHub, Python works where `curl` may not (a proxy or antivirus that intercepts TLS makes `curl` fail with `self-signed certificate in certificate chain`): the call is `GET $SUPABASE_URL/rest/v1/races?select=race_id&limit=1` with the headers `apikey` and `Authorization: Bearer`, both set to the anon key.

## Out of scope

A promotion workflow, pushing images to a registry, `arm64` builds, the `f1-mlflow` image, the slow tests in CI, required status checks (a GitHub setting, not a file), Dependabot and coverage reports.
