# Workload traces (T6.1)

## `week_v1.json`

One week of synthetic job submissions. Both evaluation arms — FCFS baseline and
carbon-aware — replay this same file, so the only difference between them is *when* jobs
are dispatched. That is what makes the comparison mean anything.

Regenerate identically with:

```bash
uv run python -m cas.cli.main eval trace
```

Seed `20260810`, start `2026-06-01T00:00:00+00:00`, 7 days, 120 jobs/day.

**The start date is fixed rather than "now".** A trace whose contents depended on when it
was generated could not be regenerated, and every number derived from it would be
unreproducible.

---

## What is in it

840 jobs, 1258.8 compute-hours.

| Class | Jobs | Share | Duration | Slack | Why it is here |
|---|---|---|---|---|---|
| `ci` | 250 | 29.8% | 5–30 min | 0.25–2 h | High count, short, nearly interactive. **The class the scheduler can do least for** — included precisely so the result is not flattered by omitting it. |
| `etl` | 187 | 22.3% | 15 min–2 h | 4–18 h | Pipelines feeding reports read the next morning. Short but generously deferrable. |
| `ml_training` | 140 | 16.7% | 2–6 h | 6–24 h | Long runs wanted "by tomorrow". Most deferrable, most to gain. |
| `db_backup` | 138 | 16.4% | 30 min–2 h | 1–6 h | Must land in a backup window. Some flexibility, not much. |
| `video_transcode` | 125 | 14.9% | 30 min–3 h | 2–12 h | Variable length, a publishing deadline rather than an interactive one. |

### Slack distribution

| min | p25 | median | p75 | max | mean |
|---|---|---|---|---|---|
| 0.25 h | 1.64 h | 5.29 h | 11.47 h | 23.95 h | 7.14 h |

**Slack is a reported parameter, not a tuning knob** (RESULTS-CONTRACT §4). It was fixed
here, on the grounds stated in the table above, *before any result had been seen*. The
headline saving moves with it, so a slack distribution chosen after seeing results would be
a dial rather than a finding. T6.5 varies it deliberately and reports the sensitivity;
nothing else may.

Note the shape: a quarter of all jobs have under 1.64 hours of slack, and the largest
single class is the least flexible one. This trace is not built to make the scheduler look
good.

### Arrival pattern

**78.8% of jobs arrive between 06:00 and 18:00 UTC.**

That clustering is the premise of the whole project (synopsis §3): batch work is created by
people, during the day, and the grid is dirtiest during the day. If arrivals were uniform
across the clock, roughly half would already land in clean periods and there would be much
less for a scheduler to win back — so a uniform trace would both understate the opportunity
and misrepresent how batch workloads actually arrive.

Weekends run at 35% of weekday volume: automated work does not stop.

---

## What this trace is not

**It is not measured.** No real cluster trace was available for this project, so every
number above — class mix, durations, resource sizes, slack ranges, arrival shape — is a
stated assumption rather than an observation. That is a real limitation of the evaluation
and belongs in the thesis as one, not buried in a generator.

What it gets right is *structure*: a realistic spread from highly deferrable to barely
deferrable, and daytime-clustered arrivals. What it cannot claim is that any particular
organisation's workload looks like this.

**Arrival hours are UTC, not local.** The whole system is UTC (ARCHITECTURE §4), and
converting per region would make the same trace different for each region — which would
break the one thing a shared trace is for. For the UK in summer this places arrivals an
hour earlier relative to the local working day than a British office would see. The effect
is bounded by how far the intensity curve moves in an hour, and the arrival profile is one
of the parameters T6.5 varies.
