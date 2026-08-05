# EIA fixtures — recorded from the live API, 2026-08-05

Captured by `scripts/record_eia_fixtures.py` against
`api.eia.gov/v2/electricity/rto/fuel-type-data`, respondent `CISO`, and replayed with
respx so no test touches the network (CONVENTIONS §5).

These were **hand-authored from documentation** for about six hours, because no API
key existed (blocker B8). Recording them for real contradicted three of those
written assumptions, which is why this file is worth reading before trusting any
documentation-derived fixture:

1. **A whole fuel type was missing.** CISO reports `GEO` (geothermal), ~706 MWh/h —
   about 3% of its mix. The factor table had no entry for it, so 3% of every US hour
   would have been silently excluded from the derived intensity. No error, no
   warning, just a permanently slightly wrong number.
2. **`OTH` is negative** (-2,908 MWh in the recorded hour). At CISO it is where net
   storage lands, so it goes negative while charging. Letting it into the denominator
   would have inflated the intensity by ~10%.
3. **Nine rows per hour**, not the eight assumed — which is what sets the page size
   in the pagination fixtures below.

And the question no hand-written fixture could have settled: **the periods are UTC.**
CISO reports **16,222 MWh of solar** in the hour labelled `T00`. That is impossible at
local midnight in California and unremarkable at 17:00 PDT, and the curve declines
across `T01` and `T02`. Had it been local time, every US series would have been
shifted seven hours and the model would have trained on it perfectly happily.

## The files

| File | What it holds | What it pins |
|---|---|---|
| `fuel_mix_hour.json` | One hour, all 9 fuels | The weighted mean: **≈66.4 gCO₂/kWh**, hand-computed in `test_eia.py` |
| `three_hours.json` | `T00`–`T02`, 27 rows | The inclusive-`end` trap (`end=T02` returns three periods), sorting, and the solar curve that proves UTC |
| `page1/2/3.json` | The same window, `length=9` | Pagination: one page per hour, `total=27` on every page |

`total` is the **full match count**, not the page size — `page1.json` holds 9 rows and
reports 27. The pagination loop depends on that. A capped response also carries
`warnings: [{"warning": "incomplete return"}]`; the adapter does not rely on it, but it
confirms the 5000-row cap is real rather than inferred.

## Re-recording

```bash
CAS_SOURCES__EIA_API_KEY=<key> uv run python scripts/record_eia_fixtures.py
```

Review the diff — a change here is a real finding. Check `period` for a timezone
shift and the `fueltype` set for codes with no emission factor; a test asserts every
reported fuel has one, so a new code fails loudly rather than quietly shrinking the
share of the grid being described. Update `RESULTS-CONTRACT.md` §4.1 if the fuel set
differs, and D-016 with what you found.

Nothing here is a secret: the recorder strips `api_key` from the echoed request
before writing, and a test asserts no fixture contains it.
