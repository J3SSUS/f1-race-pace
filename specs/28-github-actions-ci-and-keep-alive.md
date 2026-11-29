# SPEC 28 — CI and Supabase keep-alive with GitHub Actions

> **Status:** Implemented
> **Depends on:** SPEC 16 (the page and its Node tests), SPEC 17 (the exposure check), SPEC 18 (the pipeline images and `.dockerignore`)
> **Backlog:** Phase 9, "CI/CD with GitHub Actions": the CI workflow (tests on every push, image builds); the keep-alive Action moved to Phase 9 by DECISIONS 2026-11-12. The page deploy workflow (`pages.yml`) is already done and does not change.
> **Date:** 2026-11-26
> **Objective:** Add three GitHub Actions workflows, with no secrets and no image registry: ruff, pytest and the page's Node tests on every push; a build of the `data` and `ml` images when their inputs change; and a weekly read of Supabase that keeps it awake.

---

## Scope

**In:**

- Lines in `DECISIONS.md` first: what each workflow runs and when; push to any branch and no `pull_request`; actions pinned by major tag, like `pages.yml`; no secrets and no registry; the keep-alive once a week (as DECISIONS 2026-11-12) with the anon key kept as repository variables, not secrets.
- `.github/workflows/ci.yml`, on `push` to any branch and `workflow_dispatch`, one run at a time per branch (a new push cancels the older run): `uv sync --frozen`, `ruff check` and `ruff format --check` on `src scripts tests dags`, `pytest -n auto` without `--runslow`, and `node --test tests/site/js/*.test.mjs`. uv 0.11.29 (the one of the Dockerfile) and Node 24 (the one of the user's machine).
- `.github/workflows/images.yml`, on `push` to any branch when `docker/**`, `pyproject.toml`, `uv.lock`, `.dockerignore`, `docs/model_card.md.j2`, `docs/model_card_notes.md` or the workflow itself change, plus `workflow_dispatch`: builds the `data` and `ml` targets of `docker/pipeline/Dockerfile` for `linux/amd64` with the GitHub layer cache, loads each into the runner and runs a smoke import in it (the `ml` image imports its libraries, the `data` image imports `pandas` and `supabase` and has no `mlflow`). Nothing is pushed anywhere.
- `.github/workflows/supabase-keepalive.yml`, on a weekly `schedule` (Monday 06:00 UTC) and `workflow_dispatch`: one read of one row of a public table with the anon key; the run fails if the answer is not 200 with a row. It also re-enables its own workflow through the GitHub API (`actions: write` for that workflow only), so the 60 days of inactivity rule of GitHub does not switch it off during the winter.
- `pytest-xdist`, pinned, in the `dev` group so `CI` runs the suite in parallel; a plain `uv run pytest` stays serial. Measured in a fresh clone: serial 4 min 40 s, 4 workers 1 min 30 s, the same 1351 passed and 121 skipped.
- Two tests of `tests/live` that reached the real OpenF1 (the synthetic season lacked FP2 for rounds 1 and 2): `write_season` writes it and an autouse fixture in `tests/live/conftest.py` blocks the real loader (DECISIONS 2026-11-29). Tests only, no change in `src/`.
- A one-line fix so the suite passes on a clean clone: the Node test that reads the local `site/charts/explain.json` is skipped, with a message, when the file does not exist.
- Docs: the lines of `docs/backlog.md` (local) and one mention of the workflows in `docs/definition_scope_architecture.md`.
- Real check: runs of the three workflows on GitHub, one of them red on purpose.

**Out of scope (for future specs):**

- A promotion workflow, or any workflow that reaches MLflow, Airflow, the cluster or the service key (DECISIONS 2026-10-15).
- Pushing images to a registry, `arm64` builds and the `f1-mlflow` image (`docker/mlflow/Dockerfile`).
- The 121 slow tests (`--runslow`) in CI.
- Branch protection and required status checks: they are a GitHub setting, not a file.
- Changes to `pages.yml`.
- Dependabot, a Python version matrix, coverage reports and README badges.

---

## Data model

No table, column or migration. What this spec defines are three workflow files and the few names they share.

| File | `name:` | Runs on | Jobs | `permissions` | Stops after |
| --- | --- | --- | --- | --- | --- |
| `.github/workflows/ci.yml` | `CI` | `push` (any branch), `workflow_dispatch` | `tests` | `contents: read` | 30 min |
| `.github/workflows/images.yml` | `Images` | `push` (any branch, only the paths of the Scope), `workflow_dispatch` | `data`, `ml` (in parallel) | `contents: read` | 45 min |
| `.github/workflows/supabase-keepalive.yml` | `Supabase keep-alive` | `schedule` `0 6 * * 1`, `workflow_dispatch` | `ping` | `contents: read`, `actions: write` | 5 min |

`ci.yml` and `images.yml` use `concurrency: { group: <workflow>-${{ github.ref }}, cancel-in-progress: true }`: a new push cancels the older run of the same branch. The keep-alive has no concurrency.

**Steps of `ci.yml` (job `tests`, `ubuntu-latest`)**

```text
actions/checkout
astral-sh/setup-uv            version 0.11.29, cache keyed on uv.lock (the python is the one of .python-version, 3.12)
uv sync --frozen              default groups: dev and ml
uv run ruff check src scripts tests dags
uv run ruff format --check src scripts tests dags
uv run pytest -q -n auto      no --runslow; pytest-xdist, one worker per core (4 on a runner of a public repository)
actions/setup-node            node 24
node --test tests/site/js/*.test.mjs
```

**Images (`images.yml`)**

| Job | Target of `docker/pipeline/Dockerfile` | Local tag | Layer cache | Smoke test (`docker run --rm <tag> -c "..."`; the entrypoint is `python`) |
| --- | --- | --- | --- | --- |
| `data` | `data` | `f1-pipeline-data:ci` | `type=gha,scope=data,mode=max` | `import pandas, supabase, pandera`, and `importlib.util.find_spec` finds no `mlflow` and no `sklearn` |
| `ml` | `ml` | `f1-pipeline-ml:ci` | `type=gha,scope=ml,mode=max` | `import sklearn, xgboost, lightgbm, catboost, optuna, mlflow, shap, matplotlib, jinja2, markdown, evidently, pandas, supabase, pandera` |

Both build with `platforms: linux/amd64`, `load: true` and `push: false`; no `login` step, so no registry and no credential exist. Paths that trigger it: `docker/**`, `pyproject.toml`, `uv.lock`, `.dockerignore`, `docs/model_card.md.j2`, `docs/model_card_notes.md`, `.github/workflows/images.yml`.

**Keep-alive (`supabase-keepalive.yml`)**

- Repository **variables** (Settings, Secrets and variables, Variables; public by design, the page already ships the anon key): `SUPABASE_URL` and `SUPABASE_ANON_KEY`, the same names as `.env.example`. No repository secret exists in this spec.
- Request: `GET $SUPABASE_URL/rest/v1/races?select=race_id&limit=1` with the headers `apikey` and `Authorization: Bearer` set to the anon key. It passes only if the answer is HTTP 200 and the JSON has one row; any other answer fails the run, so GitHub emails the failure.
- Last step: `gh api --method PUT repos/$GITHUB_REPOSITORY/actions/workflows/supabase-keepalive.yml/enable` with `GH_TOKEN: ${{ github.token }}`, which resets the 60 days of inactivity of GitHub for this workflow.

Actions are pinned by major tag, like `pages.yml`: `actions/checkout`, `actions/setup-node`, `astral-sh/setup-uv`, `docker/setup-buildx-action` and `docker/build-push-action` (the current major of each is checked when the files are written).

---

## Implementation plan

1. **Decisions first.** Lines in `DECISIONS.md`: the three workflows and their triggers (push to any branch, no `pull_request`); `ruff` and `pytest` without `--runslow` and Node in CI; images only when their inputs change, `linux/amd64`, loaded and smoke-tested, never pushed; the keep-alive once a week with the anon key in repository variables and the self re-enable; actions pinned by major tag; the finding of the clean clone and what is done about it (step 2); `pytest-xdist` in CI only (line of 2026-11-27, already written).
2. **Make the suite pass on a clean clone, and in parallel.** `pytest-xdist` (exact version, 3.8.0) goes into the `dev` group of `pyproject.toml` with `uv.lock` updated; `[tool.pytest.ini_options]` does not change. The test `the real explain.json of the champion gives its 15 features` in `tests/site/js/features.test.mjs` reads `site/charts/explain.json`, which is local only (`.gitignore`, it carries MLflow run ids, DECISIONS 2026-11-12). It is skipped, with a message that says why, when the file does not exist; where it exists it still runs. Nothing else changes. Check: in a fresh `git clone` in a temporary folder, `uv sync --frozen`, then `ruff check` and `ruff format --check` on `src scripts tests dags`, `uv run pytest -q` and `node --test tests/site/js/*.test.mjs` all pass; `uv run pytest -n 4 -q` also passes there with the same counts (1351 passed, 121 skipped), twice in a row; in the working tree the test still runs and passes and a plain `uv run pytest` is still serial.
3. **`ci.yml`.** The workflow of the Data model. Check locally: the YAML parses and `uv run` of its commands passes in the clean clone of step 2.
4. **`images.yml`.** The two jobs with their targets, tags, cache and smoke tests. Check locally: the YAML parses, and the two smoke commands, written as they are in the file, give the expected result in the images the user already has (`f1-pipeline-ml:0.1.0` and, if present, `f1-pipeline-data:0.1.0`; Docker commands are run by the user).
5. **`supabase-keepalive.yml`.** The `ping` job and the re-enable step. The user adds the two repository variables `SUPABASE_URL` and `SUPABASE_ANON_KEY` (Settings, Secrets and variables, Variables). Check locally: the YAML parses, the request, with the anon key from `.env` and without printing it, returns HTTP 200 with one row, and with a made-up key the command exits non-zero.
6. **Docs.** One mention of the workflows in `docs/definition_scope_architecture.md` and the ticks of `docs/backlog.md` (local).
7. **Real runs on GitHub.** The user pushes the branch and checks together with Claude: (a) `CI` green; (b) `Images` started (the branch changes `.github/workflows/images.yml`) and green; (c) a push that changes only a file of `docs/` does not start `Images`; (d) a throwaway branch with a deliberate `ruff` error makes `CI` red and is then deleted; and (e) **after the merge to `main`**, because GitHub only offers `workflow_dispatch` and `schedule` for a workflow that is on the default branch, `Supabase keep-alive` launched by hand is green and its re-enable step ends with HTTP 204. The times of each run go into `DECISIONS.md`.

---

## Acceptance criteria

- [x] `DECISIONS.md` has the lines of step 1, dated before any workflow file of this spec.
- [x] In a fresh clone of the branch (no `.env`, no `data/`, no `site/charts/explain.json`), after `uv sync --frozen`: `ruff check` and `ruff format --check` on `src scripts tests dags` pass, `uv run pytest -q` and `uv run pytest -n 4 -q` pass with the same counts and `node --test tests/site/js/*.test.mjs` passes, with the `explain.json` test reported as skipped.
- [x] `pytest-xdist` is pinned to an exact version in the `dev` group, `pyproject.toml` has no `-n` option (a plain `uv run pytest` is serial) and the `data` and `ml` images do not install it.
- [x] In the working tree, where `site/charts/explain.json` exists, that test runs (it is not skipped) and passes.
- [x] The three workflow files parse as YAML and declare the triggers, jobs, `permissions` and time limits of the Data model.
- [x] No workflow uses `secrets.*`, logs into a registry or pushes an image (`push: false`, no login action), and `ci.yml` has no `--runslow` and no `pull_request` trigger.
- [x] `pages.yml` is not modified (an empty `git diff` for that file).
- [x] A push of the branch starts `CI` and it ends green.
- [x] A push that changes `.github/workflows/images.yml` (or `docker/pipeline/Dockerfile`, `pyproject.toml`, `uv.lock`) starts `Images`, and its two jobs end green with their smoke tests passing.
- [x] A push that changes only a file of `docs/` does not start `Images`.
- [x] The smoke test of the `data` image shows that `mlflow` and `sklearn` cannot be imported in it, and the one of the `ml` image imports all its libraries, Evidently included.
- [x] A push to a throwaway branch with a deliberate `ruff` error ends `CI` red at the `ruff check` step; the branch is deleted afterwards.
- [x] The request of the keep-alive, with the anon key from `.env` and without printing it, answers HTTP 200 with one row; with a made-up key the command exits non-zero.
- [x] After the merge to `main`, `Supabase keep-alive` launched with `workflow_dispatch` ends green: the request answers 200 with one row and the re-enable call answers 204.
- [x] The repository has the two Variables `SUPABASE_URL` and `SUPABASE_ANON_KEY` and no Secret was created for this spec.
- [x] The duration of each real run (`CI`, `Images` `data` and `ml`, keep-alive) is recorded in `DECISIONS.md`.
- [x] `docs/definition_scope_architecture.md` mentions the three workflows and the Phase 9 lines of `docs/backlog.md` are ticked.

---

## Decisions

- **Yes:** three workflow files (`ci.yml`, `images.yml`, `supabase-keepalive.yml`). A path filter works for a whole workflow, and each one has its own `permissions` (only the keep-alive gets `actions: write`).
- **No:** one file with a filter per job. It needs a third-party action to filter paths inside a job.
- **Yes:** `push` to any branch and `workflow_dispatch`, no `pull_request`. The branches of the project live in the same repository, so the push already shows its result on the pull request; with both triggers every commit would run twice.
- **Yes:** `ruff check` and `ruff format --check` on `src scripts tests dags`. **No:** on the whole repository: `ruff format --check .` also looks at the `.md` of `specs/` and a notebook, and fails today.
- **Yes:** `pytest` without `--runslow`. **No:** the 121 slow tests in CI: they log real models and take minutes; the user runs them before closing a spec.
- **Yes:** `pytest-xdist` in CI only (`-n auto`), pinned in the `dev` group: it cuts the suite from 4 min 40 s to 1 min 30 s in a fresh clone with 4 workers and the same results. **No:** `-n auto` by default in `pyproject.toml`: it would change how the user runs and debugs tests. **No:** speeding up single tests (the two slowest take 14 and 18 s, the next 38 take 1 to 3 s, mostly a SQLite MLflow store per test): more work and more risk for less gain.
- **Yes:** the Node tests of the page in CI.
- **Yes:** skip, with a message, the Node test that reads the local `site/charts/explain.json`. **No:** versioning the file again: it carries MLflow run ids (DECISIONS 2026-11-12). **No:** a sample `explain.json` in `tests/site/golden/`: it tests less and is one more file to keep in sync.
- **Yes:** build the images only when their inputs change, for `linux/amd64` only, load them into the runner, run a smoke import in each and push nothing. The goal is to catch a broken Dockerfile or `uv.lock`, and an import that fails inside the image (the Dockerfile itself warns that the build passes and the import fails without `libgomp`).
- **No:** build on every push (minutes of runner and 1.8 GB for changes that touch only tests or docs). **No:** `arm64` by emulation (QEMU): easily 30 minutes or more for `ml`; the pods of kind already prove the arm64 image. **No:** a registry: the user loads the images into kind by hand.
- **No:** the `f1-mlflow` image: it was not asked for and it has its own Dockerfile.
- **Yes:** the keep-alive once a week, Monday 06:00 UTC, as DECISIONS 2026-11-12 says. The user chose it over twice a week; it leaves no margin if GitHub delays a run, because Supabase pauses a free project after 7 days without activity, and `workflow_dispatch` is there to run it by hand.
- **Yes:** the anon key in repository **Variables**, not Secrets: it is public by design (the page ships it and RLS is read-only), so the keep-alive stays inside "no secrets". **No:** the service key in GitHub, ever.
- **Yes:** the keep-alive re-enables its own workflow with the GitHub API (`actions: write` for that workflow only) so the 60 days of inactivity rule of GitHub does not switch it off during the winter. **No:** accepting the risk. **No:** empty commits to an auxiliary branch.
- **Yes:** actions pinned by major tag, like `pages.yml`. **No:** full SHAs: safer, but `pages.yml` would need the same change to be consistent and every update is more work.
- **Yes:** uv 0.11.29 (the Dockerfile's), Node 24 (the user's machine) and the Python of `.python-version`, so CI runs the versions the project already uses.
- **Yes:** `timeout-minutes` on every job and `concurrency` with `cancel-in-progress` for `CI` and `Images`.
- **No:** branch protection or required checks in this spec: they are GitHub settings, not files, and the user can switch them on once the checks are green.

---

## Risks

| Risk | Mitigation |
| --- | --- |
| The CI is red on its first run because a test only passes with local files. One was found by testing in a clean clone (the `explain.json` Node test). | Step 2 fixes it before the workflows exist, and a criterion checks the suite in a fresh clone. A later local-only dependency shows up in the first push that has it. |
| `schedule` and `workflow_dispatch` only work for a workflow that is on the default branch, so the keep-alive cannot be launched or run on its calendar from the feature branch. | Its real check (the criterion about `workflow_dispatch`) is done after the merge to `main`; `CI` and `Images` are checked from the branch because `push` uses the file of the pushed commit. The spec stays `Approved` until that check is done, as SPEC 15 does. |
| GitHub switches off scheduled workflows after 60 days without activity in the repository, and the project is idle from December to March. | The keep-alive re-enables itself on every run. Its first real run checks the 204; if the call ever fails the run is red and GitHub emails it. |
| Once a week leaves no margin against the 7 days after which Supabase pauses a free project. | `workflow_dispatch` runs it by hand and a failure emails the user. Twice a week is a one-line change of the `cron`; the choice is recorded in Decisions. |
| The `ml` build is heavy: 1.8 GB, a runner with about 14 GB of free disk and a cache of 10 GB per repository. | Only built when its inputs change, one platform, layers cached with `scope=ml`. If a run ends with "No space left on device", a step that frees disk is added then, not before. |
| Actions minutes: a job of about 3 to 4 minutes per push (the suite in parallel, plus `uv sync`, `ruff` and Node) and an image build cost nothing in a public repository (the page needs it public) but would count if it becomes private. | Path filters and `cancel-in-progress` cut the runs; if the repository goes private this spec is revisited. |
| A test that only passes in serial (it depends on the order or on a file shared with another test) fails at random in parallel. | None showed up in three parallel runs of the suite in a fresh clone; if one does, that test is fixed or run alone, and `-n` is lowered, not removed silently. A plain `uv run pytest` stays serial to compare. |
| The amd64 build passes while a future dependency has no `arm64` wheel, which is what the pods of kind run. | The CI cannot see it. The user's own `docker build` before loading an image into kind catches it, as in SPEC 26, step 9. |
| A major tag of an action moves or its input changes. | The first real run shows it; the tags are the same kind as the ones of `pages.yml` and the versions of uv and Node are pinned. |
| The smoke test of the `data` image fails if someone deliberately adds `mlflow` to the base dependencies. | That breaks the split of SPEC 18, also checked by `tests/test_dependency_split.py`; both are changed together. |

---

## What is **not** in this spec

- A promotion workflow, or any workflow that reaches MLflow, Airflow, the cluster or the service key.
- Publishing images to a registry, `arm64` builds and the `f1-mlflow` image.
- The 121 slow tests in CI.
- Branch protection and required status checks.
- Changes to `pages.yml`.
- Dependabot, a Python version matrix, coverage reports and README badges.

Each one of those, if it lands, goes in its own spec.
