# Dashboard figures (T5.5)

Captured at 1366×768 against the real API and a real database, on 2026-08-10.

| File | View |
|---|---|
| `01-live-signal.png` | Live carbon signal — current intensity, 24h sparkline |
| `02-forecast.png` | 48h forecast, q50 inside the q10–q90 band |
| `03-deferred-queue.png` | Deferred queue (empty state — see note below) |
| `04-dispatch-timeline.png` | Dispatches over the measured intensity curve |
| `05-cumulative-avoided.png` | Cumulative avoided, with the three honesty figures |

## What is real in these figures, and what is not

**This matters more than the pictures.** These are an illustration of the mechanism, not
an evaluation result. The measured comparison against baselines is Phase 6, with a proper
experimental protocol. Do not present these numbers as the project's results.

### Real

- **The carbon intensity.** Every point, in every chart. Measured half-hourly data from the
  UK National Grid ESO API, collected and stored by this system's own collector and
  backfill.
- **The forecast.** The trained LightGBM model (`UK/full/20260805T1641-seed42`), issued as
  of each simulated moment — features built only from data available at that moment, so the
  solver saw the same imperfect prediction it would have seen at the time. No hindsight.
- **The scheduling.** Admission checks, deadline-safety margins, CP-SAT placement, slot
  release, the guard's forced dispatches, and the attribution arithmetic are all the
  production code path, called directly.

### Not real

- **The workload.** There is no client workload to replay, so the 20 jobs are synthetic:
  durations, resource sizes and deadlines drawn from a fixed seed (`scripts/seed_demo.py`).
  Everything downstream is real machinery operating on an invented queue.
- **The execution.** No process runs. A job completes when the simulated clock passes its
  dispatch time plus its duration, so measured runtime equals the estimate exactly. Real
  runtimes drift, which is why `cas/attribution/energy.py` exists.

## The scenario behind these figures

Reproduce with:

```bash
uv run python scripts/seed_demo.py --hours 36 --jobs 20
uv run python scripts/seed_demo.py --purge   # remove it again
```

A 36-hour replay, 20 jobs:

| | |
|---|---|
| dispatched | 20 / 20 |
| forced by the deadline guard | 1 |
| avoided | 18.2 gCO₂e (5.8% reduction) |
| **deadline violations** | **0** |
| jobs that ended up dirtier | 6 |
| rejected at submission | 0 |

The six negative jobs are not an embarrassment to be cropped out — they are what a real
forecast error costs, and `05-cumulative-avoided.png` shows them at the same visual weight
as the headline. A figure showing only the saving would be measuring the wrong thing
convincingly.

The saving here (5.8%) is lower than the same script's 36-hour/14-job run (10.0%). Both are
single scenarios on one grid over one window; neither is an estimate of the system's
effect. That is what Phase 6 is for.

## Note on the deferred queue figure

`03-deferred-queue.png` shows the empty state, because by the end of the replay every job
had been dispatched. It is included deliberately: "nothing is waiting" is a normal, healthy
state, and distinguishing it from "this view is broken" is a real design requirement. A
populated version needs a capture taken mid-replay.

## Note on what these figures caught

Taking them was not a formality. The first capture exposed a bug no test had: the intensity
endpoint had no upper time bound, so it returned the source's forward estimates alongside
settled readings, and the live-signal view drew about sixty hours under a heading reading
"last 24 hours, measured, not forecast" — presenting a forecast row as the current reading.
The series looked entirely plausible. Fixed, with a regression test in
`tests/integration/test_api_contract.py`.

Three chart defects went with it: a y axis whose ticks were neither sorted nor round, a
48-hour x axis carrying a single label, and a caption claiming "14 dispatches in this
window" over a picture showing seven.

## Note on the dotted underlines

Terms of art — counterfactual, slack consumed, jobs that lost, forced by the deadline
guard — carry a definition on hover (T5.7). A reader of the printed figure will not see
them, so any figure used in the thesis needs its caption to define the terms it shows.

The green "Live" dot in the header means the dashboard is receiving server-sent events. It
is not a health indicator for the scheduler: the views poll regardless, and the dot going
grey means the page is refreshing a little more slowly, nothing more.
