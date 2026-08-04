"""Carbon-Aware Compute Scheduler.

Defers batch compute jobs into low-carbon grid windows under hard deadline
constraints. Subpackages map 1:1 onto the synopsis modules M1-M10 so that each
module can be tested, and written about, in isolation.

    core         cross-cutting: settings, logging, errors, time
    data         M1  Carbon Data Collector
    forecast     M2  Forecasting Service
    schedule     M3  Job Queue & Admission
                 M4  Optimisation Engine (CP-SAT)
                 M5  Deadline Safety Guard
    k8s          M6  Kubernetes Integration
                 M7  CI Runner Plugin
    attribution  M8  Attribution & Reporting
    api          HTTP surface over all of the above
    cli          operator entry points

M9 (Analytics Dashboard) lives in `web/`; M10 (Evaluation Harness) in `eval/`.
"""

__version__ = "0.1.0"
