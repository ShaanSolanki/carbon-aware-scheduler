# Carbon-Aware Compute Scheduler

Defers batch compute jobs to low-carbon electricity windows **without ever
missing a deadline.**

Most batch work — nightly builds, model training, backups, transcoding — does not
care *when* it runs, only that it finishes by some time. Grid carbon intensity
varies by a large factor across a day. This scheduler exploits that: it forecasts
the grid, decides the cleanest feasible window for each job, and dispatches it
there. A watchdog that runs independently of the optimiser guarantees that no job
ever misses its deadline, no matter how wrong the forecast is.

> **Status:** under active development. See `../build/STATE.md` for progress.
> Numbers are not quoted here until there is a committed, seeded evaluation run
> behind them (CONVENTIONS §10).

## Setup

Requires **Docker** and **[uv](https://docs.astral.sh/uv/)**. Nothing else — the
default data sources need no API keys.

```bash
cp .env.example .env      # defaults work as-is
make install              # creates the Python 3.11 venv, syncs locked deps
make up                   # Postgres/TimescaleDB + Redis
make migrate              # apply schema
make check                # lint + format + types + tests
```

## Module map

The package layout mirrors the ten modules in the project synopsis, so each
module is independently testable and maps 1:1 onto a thesis section.

| # | Module | Lives in |
|---|---|---|
| M1 | Carbon Data Collector — polls grid carbon + weather, backfills history, works offline via cache | `src/cas/data/` |
| M2 | Forecasting Service — gradient-boosted 48h forecast with uncertainty bands | `src/cas/forecast/` |
| M3 | Job Queue & Admission — accepts jobs with deadline + resource estimate, validates feasibility | `src/cas/api/routers/jobs.py`, `src/cas/schedule/admission.py` |
| M4 | Optimisation Engine — OR-Tools CP-SAT, assigns jobs to cleanest slots under capacity limits | `src/cas/schedule/solver.py` |
| M5 | **Deadline Safety Guard** — independent watchdog, force-dispatches at-risk jobs | `src/cas/schedule/guard.py` |
| M6 | Kubernetes Integration — existing Jobs/CronJobs opt in via one annotation | `src/cas/k8s/` |
| M7 | CI Runner Plugin — nightly builds deferred to clean windows | `.github/workflows/`, `src/cas/k8s/` |
| M8 | Attribution & Reporting — per-job CO₂ avoided + deadline slack consumed | `src/cas/attribution/` |
| M9 | Analytics Dashboard — React + Tailwind, live signal, forecast, queue, savings | `web/` |
| M10 | Evaluation Harness — replays real traces vs baseline into the results table | `eval/` |

## How the deadline guarantee works

The guarantee is **structural, not statistical.** It does not depend on the
forecast being accurate.

```
latest_safe_start(job) = deadline − duration − margin
margin                 = clamp(k · forecast_sigma, MIN_MARGIN, MAX_MARGIN)
```

The Safety Guard ticks more often than the optimiser (60 s vs 5 min) and runs
outside it. Once `now ≥ latest_safe_start`, the job is dispatched immediately and
carbon is ignored entirely. A solver crash, a solver timeout, a garbage forecast,
or a dead upstream API therefore cannot cause a missed deadline — the worst case
is that the job runs at a dirty time, not late.

See `../build/ARCHITECTURE.md` §7.

## Honest accounting

Two things to be clear about, stated here and again in the thesis:

- **Energy is estimated**, not measured at the wall. It is derived from allocated
  CPU/memory and measured runtime via documented coefficients. The *saving ratio*
  is far more robust than the absolute gCO₂ figures, because the identical energy
  model is applied to both the baseline and the carbon-aware arm.
- **The counterfactual uses observed intensity, never forecast** intensity.
  Using the forecast would make the reported saving unfalsifiable.

## Layout

```
src/cas/        core, data, forecast, schedule, attribution, k8s, api, cli
web/            React + TS + Tailwind + Recharts dashboard (Vite)
deploy/         docker-compose, helm chart, kind cluster config
eval/           workload traces, replay harness, committed reports
migrations/     alembic
tests/          unit, integration, e2e, property
thesis/         thesis source + figures + PPT
docs/           SRS, design doc, test report, setup guide
```

## Development

`make check` is the gate: `ruff check` + `ruff format --check` + `mypy src` +
`pytest`. CI runs the same target. Conventions live in `../build/CONVENTIONS.md`.
