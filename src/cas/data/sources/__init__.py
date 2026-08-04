"""Source adapters for M1, one module per upstream provider.

The primary source is the UK National Grid ESO API: keyless, 30-minute
granularity, history back to 2018, and it publishes its own 48-hour forecast
which serves as the strongest evaluation baseline (DECISIONS D-001, D-002).

US EIA and Electricity Maps adapters are key-gated and are never a hard
dependency — the whole system runs with zero credentials configured.
"""
