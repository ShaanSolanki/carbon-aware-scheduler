"""M8 — Attribution & Reporting.

Answers "how much CO2 did deferring this job actually avoid, and how much
deadline slack did it cost?"

Energy is **estimated** from allocated CPU/memory and measured runtime via
documented coefficients (ARCHITECTURE §8) — it is not measured at the wall, and
the thesis says so in both the methodology and the limitations.

The counterfactual integral uses **observed** intensity over the interval the
job would have occupied had it run immediately, never forecast intensity.
Using the forecast would make the reported saving unfalsifiable.
"""
