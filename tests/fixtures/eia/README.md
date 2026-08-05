# EIA fixtures — HAND-AUTHORED, NOT RECORDED

Every other fixture directory in this repo was captured from a live API by a
`scripts/record_*_fixtures.py` script. **These were not.** No EIA API key existed
when the adapter was written (blocker B8), so these payloads were written by hand
from the published v2 API documentation.

That matters, and it is recorded as **D-016** in `build/DECISIONS.md`. On the two
adapters that *were* recorded, probing the real API contradicted the written
assumptions four separate times (D-013, D-014, D-015). A fixture written from
documentation cannot catch that class of error — it can only prove the adapter
agrees with what we assumed.

So the tests here prove the **derivation logic** (weighted mean, exclusions,
pagination, the inclusive-`end` filter), which is ours and is worth pinning. They
prove nothing about the upstream's actual response shape or timezone.

## When a key arrives

```bash
CAS_SOURCES__EIA_API_KEY=<key> uv run python scripts/record_eia_fixtures.py
```

Then review the diff. A change in these files is a real finding, not noise —
especially in `period` (the UTC assumption in `eia.py`) and in the set of
`fueltype` codes. Update `RESULTS-CONTRACT.md` §4 if the fuel set differs.

Nothing in these files is a secret: the recording script strips `api_key` from
every URL before writing.
