# Running a demo

Everything you need to show the system working, in order. Takes about five minutes.

Nothing here is a special demo mode — `cas run local` runs the same five components the
Kubernetes deployment runs. Only the executor differs: it starts local subprocesses instead
of creating Kubernetes Jobs.

---

## Before the demo

**1. Start Postgres and Redis**

```bash
make up
```

**2. Make sure there is recent carbon data**

The dashboard shows the last 24-48 hours, so the database needs readings that recent. If
the collector has not been running:

```bash
uv run python -m cas.cli.main backfill --region UK --start 2026-08-08 --end 2026-08-12
```

Use today's date and two days ahead. Weather is fetched at the same time and is needed for
the *forecast* horizon, which runs 48 hours past now — so the end date must be ahead of
today, not equal to it.

**3. Clear anything left from a previous run** (optional)

```bash
uv run python scripts/seed_demo.py --purge
```

---

## The demo

You need **three terminals**. Leave all three running.

**Terminal 1 — the API**

```bash
uv run uvicorn cas.api.app:build --factory --port 8000
```

If port 8000 is taken, use `--port 8123` and pass `--api http://127.0.0.1:8123` to the
submit commands below, and start the dashboard with
`CAS_API_URL=http://127.0.0.1:8123 npm run dev`.

**Terminal 2 — the scheduler**

```bash
uv run python -m cas.cli.main run local --scheduler-interval 20 --guard-interval 20
```

This is the part that actually schedules and runs work: the CP-SAT solver loop, the
Deadline Safety Guard, the slot releaser and the execution supervisor.

**Without this running, submitted jobs stay QUEUED forever** and the dashboard shows a
queue that never moves. The API only accepts jobs; it does not schedule them.

The 20-second intervals are for the demo only. In production the solver re-optimises every
300s and the guard ticks every 60s; at those defaults you would be standing in front of
people waiting five minutes for a placement to appear.

**Terminal 3 — the dashboard**

```bash
cd web && npm run dev
```

Open <http://localhost:5173>.

---

## Submitting jobs

```bash
uv run python -m cas.cli.main submit demo
```

Seven jobs, spanning eighteen hours of slack down to none:

| Job | Runs for | Slack |
|---|---|---|
| ML training run | 3 h | 18 h |
| Video transcoding batch | 2 h | 12 h |
| Nightly ETL | 1 h | 8 h |
| Database backup | 1 h | 4 h |
| CI test suite | 30 min | 2 h |
| Report generation | 30 min | 30 min |
| Impossible job | 2 h | *negative* |

Or submit one of your own:

```bash
uv run python -m cas.cli.main submit job --duration 1h --deadline 9h --cores 4 --mem 8
```

### What the jobs actually do — say this before you are asked

**By default, nothing.** The executor runs `python -c "time.sleep(N)"` for each job's
estimated duration. A real subprocess starts, occupies the right amount of wall-clock time,
is measured, and exits — so the dispatch, the timing, the measured runtime and the
completion are all genuine. The computation is not.

That is the right default (the scheduler cannot know what anybody's jobs do), but state it
rather than letting someone find out. "We ran the job" and "we waited exactly as long as
the job would have taken" are different claims, and only the second one is true here.

To run something real:

```bash
uv run python -m cas.cli.main run local --command "python my_training.py --ref {external_ref}"
```

Placeholders: `{job_id}`, `{external_ref}`, `{cores}`, `{mem_gb}`, `{duration_s}`.

One thing this does *not* change: **energy is modelled, not metered.** There is no
wattmeter in the system, so `cores × W_per_core + mem × W_per_GB + base` is a stated
assumption with a sensitivity analysis behind it (RESULTS-CONTRACT §4) whether the CPU was
busy or asleep. Running real work makes the demo more convincing; it does not make the
energy figures measured.

What *is* measured throughout: the grid carbon intensity (real half-hourly UK data), and
the interval each job actually occupied.

---

## What to point at

Give it about thirty seconds after submitting, then walk through the dashboard.

**1. The spread of placements is the whole argument.** On the deferred queue, the jobs with
the most slack are placed overnight; the ones with little slack are placed now. Nobody has
to take the claim on trust — the ordering is visible.

In a typical run: ML training (18 h slack) and the transcode batch (12 h) get placed around
22:00, in the overnight trough. The ETL, backup and CI jobs sit near the current hour. The
report, with 30 minutes of slack, goes straight to RUNNING — there was never anywhere else
for it to go.

**2. The rejection is a feature.** The seventh job is refused with a 422 and a reason:
a two-hour job cannot meet a deadline one hour from now. Worth saying out loud, because a
system that accepted it and then missed the deadline would look identical up to the moment
it failed.

**3. The "forced dispatch at ..." line on every acceptance.** That is the Deadline Safety
Guard's bound — the moment it stops caring about carbon and runs the job regardless. It is
computed from the deadline minus the duration minus a safety margin sized from forecast
uncertainty, and it is why the deadline guarantee is structural rather than hopeful.

**4. The dispatch timeline** (once a few jobs have run) shows dispatches over the measured
intensity curve. Green dots are placements the solver chose; red triangles are jobs the
guard rescued. Both are shown — the forced ones are the cost of the guarantee.

**5. Cumulative avoided** carries three numbers beside the headline: deadline violations,
jobs that ended up dirtier anyway, and jobs rejected at submission. A saving quoted without
those three does not mean anything, because a scheduler can hit any carbon target by
missing deadlines and any deadline record by refusing work.

**6. The green "Live" dot** in the header means the dashboard is on the event stream. Kill
the API in terminal 1 and it turns grey within about 40 seconds while the numbers stay on
screen; restart it and it goes green again with no page refresh.

---

## If something looks wrong

**Jobs stay QUEUED and never move.** Terminal 2 is not running, or it cannot reach Postgres
or Redis. Check its output.

**Charts are empty.** No carbon data for the window. Run the backfill above with an end
date ahead of today.

**"interval is uncalibrated" on the forecast view.** The model has no conformal calibration
stored, so the q10-q90 band is the raw one and is narrower than it should be. Honest to
show, but `cas backtest` fixes it if there is time before the demo.

**"degraded: no weather input".** Weather does not cover enough of the 48-hour horizon.
Same fix: backfill further ahead.

**The dashboard says "Polling" instead of "Live".** Redis is not reachable from the API, so
there is no event stream. The dashboard still works — every view polls — it just updates
more slowly. Nothing to fix mid-demo.

---

## After the demo

Stop the three terminals with Ctrl-C, then:

```bash
uv run python scripts/seed_demo.py --purge   # if you used the seeded scenario
```

The `submit demo` jobs use `demo-` references and are left in place; delete them the same
way if you want a clean slate.
