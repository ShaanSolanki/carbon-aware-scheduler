"""M2 — Forecasting Service.

Produces a 48-hour carbon intensity forecast with uncertainty bands: LightGBM
quantile models at q10/q50/q90 over horizon buckets, plus the baselines the
thesis compares against (persistence, seasonal average, and the grid operator's
own published forecast).

Two properties are load-bearing:

* **Leakage-safe by construction.** No feature at time `t` may use data from
  after `t`. Asserted by test, not by convention.
* **The q10-q90 spread is consumed by the Deadline Safety Guard** to size its
  dispatch margin, so calibration of the interval is a correctness concern, not
  only an accuracy one.
"""
