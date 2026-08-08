"""Data transfer cost model for multi-region scheduling (T4.1, ARCHITECTURE §6).

Moving a job to a cleaner grid is only worth it if the **move itself** does not cost more
carbon than it saves. This module prices that move, in both the currencies that matter:

    transfer_h    = input_data_gb * 8 / bandwidth_gbps / 3600
    transfer_gco2 = input_data_gb * TRANSFER_KWH_PER_GB * intensity_at_source_now

Time, because the transfer eats into the job's slack and the deadline constraint has to
account for it. Carbon, because the network is not free.

**The whole point of this file is to be able to say no.** A carbon-aware scheduler that
relocates work whenever the destination looks cleaner is not measuring anything — it is
assuming the answer. A 500 GB job moved to save 40 gCO2eq/kWh loses that argument
decisively, and T4.1's DoD requires the losing direction to be tested as explicitly as the
winning one.

**Intensity is taken at the source, now, not at the destination.** The bytes leave from
where they currently are, over the network that exists at the moment of the move — so the
grid that powers that transfer is the source's, at the time the decision is taken. Charging
it at the destination's future intensity would credit the transfer with the very saving it
is supposed to be justifying.
"""

from __future__ import annotations

import math

#: Energy to move one gigabyte across a fixed-line network, in kWh.
#:
#: **A stated assumption, not a measurement** (RESULTS-CONTRACT §4). Published estimates
#: vary by more than an order of magnitude depending on year, network boundary and
#: allocation method — Aslan et al. (2018) put fixed-line transmission at roughly
#: 0.06 kWh/GB for 2015 and observe it roughly halving every two years, so a current
#: figure is plausibly much lower.
#:
#: **0.06 is deliberately the conservative end**, and conservative here means *transfer
#: looks expensive*. That biases the scheduler against relocation, which is the safe
#: direction for a thesis: it can only understate the multi-region benefit, never
#: manufacture one. T6.5's sensitivity analysis varies it.
DEFAULT_KWH_PER_GB = 0.06

#: Assumed inter-region bandwidth, in gigabits per second.
DEFAULT_BANDWIDTH_GBPS = 1.0

_BITS_PER_BYTE = 8
_SECONDS_PER_HOUR = 3600


def transfer_hours(*, input_data_gb: float, bandwidth_gbps: float) -> float:
    """Wall-clock hours to move `input_data_gb` at `bandwidth_gbps`.

    Gigabytes to gigabits is a factor of 8 — the units the two figures are quoted in
    differ, and conflating them understates the transfer by that factor. It is the easiest
    mistake to make here and the hardest to notice, because the result stays plausible.
    """
    if input_data_gb < 0:
        raise ValueError(f"input_data_gb cannot be negative, got {input_data_gb}")
    if bandwidth_gbps <= 0:
        raise ValueError(f"bandwidth_gbps must be positive, got {bandwidth_gbps}")
    return input_data_gb * _BITS_PER_BYTE / bandwidth_gbps / _SECONDS_PER_HOUR


def transfer_gco2(
    *, input_data_gb: float, source_intensity: float, kwh_per_gb: float = DEFAULT_KWH_PER_GB
) -> float:
    """Emissions of moving `input_data_gb`, in gCO2eq.

    `source_intensity` is the grid intensity where the data currently sits, at the moment
    of the decision — see the module docstring for why it is not the destination's.
    """
    if input_data_gb < 0:
        raise ValueError(f"input_data_gb cannot be negative, got {input_data_gb}")
    if not math.isfinite(source_intensity) or source_intensity < 0:
        # A corrupt intensity must not be able to make a transfer look free. T3.9 found
        # exactly this class of bug in the forecast path; the same rule applies here.
        raise ValueError(
            f"source_intensity must be finite and non-negative, got {source_intensity}"
        )
    return input_data_gb * kwh_per_gb * source_intensity


def relocation_is_worthwhile(
    *, home_gco2: float, away_gco2: float, transfer_cost_gco2: float
) -> bool:
    """Whether moving the job actually reduces total emissions.

    Stated as its own named function because it is the one judgement T4.1 exists to make,
    and because the comparison is easy to write the wrong way round. The test for the
    losing direction asserts on this directly.

    Ties do not relocate. Moving data for zero benefit spends bandwidth and adds a failure
    mode in exchange for nothing.
    """
    return away_gco2 + transfer_cost_gco2 < home_gco2
