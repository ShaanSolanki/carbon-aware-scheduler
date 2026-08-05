"""Forecast evaluation figures (T2.4, RESULTS-CONTRACT §2).

Two artifacts, and they answer different questions:

* `mae_by_horizon.png` — how accuracy decays with horizon, for us and every baseline.
  This is where the thesis' "we beat persistence and seasonal-average at all horizons"
  claim is either visible or absent.
* `calibration.png` — whether the q10-q90 interval means what it says. **A correctness
  figure, not a diagnostic:** the Safety Guard's margin comes from this spread
  (ARCHITECTURE §7), so a badly calibrated interval is a safety defect and the figure
  is drawn to make that obvious rather than subtle.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from cas.core.logging import get_logger
from cas.forecast.backtest import MODEL_NAME, BacktestReport

log = get_logger(__name__)

DPI = 300
FIGSIZE = (9.0, 5.0)

#: Our model first and in the strongest colour; baselines in muted tones. A reader
#: should be able to find our line without consulting the legend.
SERIES_STYLE: dict[str, tuple[str, str, float]] = {
    MODEL_NAME: ("#1f4e79", "-", 2.4),
    "official": ("#c0504d", "--", 1.8),
    "seasonal_average": ("#4f6228", "-.", 1.6),
    "persistence": ("#808080", ":", 1.6),
}

LABELS: dict[str, str] = {
    MODEL_NAME: "our model (LightGBM q50)",
    "official": "official grid forecast",
    "seasonal_average": "seasonal average",
    "persistence": "persistence",
}


def _style(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(visible=True, alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _caption(fig: Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=7.5, style="italic", color="#444444", wrap=True)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    log.info("figure.written", path=str(path))
    return path


def mae_by_horizon(report: BacktestReport, out_dir: Path) -> Path:
    """MAE against horizon for every forecaster that produced predictions."""
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for name, metrics in report.forecasters.items():
        points = sorted(metrics.by_horizon.items())
        if not points:
            continue
        colour, style, width = SERIES_STYLE.get(name, ("#333333", "-", 1.5))
        label = LABELS.get(name, name)
        if metrics.coverage_of_targets < 0.99:
            # The official baseline usually covers a fraction of the window; saying so
            # on the figure stops a reader comparing two different samples by eye.
            label += f" — only {metrics.coverage_of_targets:.0%} of targets"
        ax.plot(
            [horizon for horizon, _ in points],
            [m.mae for _, m in points],
            color=colour,
            linestyle=style,
            linewidth=width,
            marker="o",
            markersize=5,
            label=label,
        )

    _style(
        ax,
        title=f"Forecast error by horizon — {report.region}",
        xlabel="Horizon (hours ahead)",
        ylabel="MAE (gCO₂eq/kWh)",
    )
    ax.legend(frameon=False, fontsize=9)

    _caption(
        fig,
        f"{report.issues_evaluated:,} issue times, {report.eval_start[:10]} to "
        f"{report.eval_end[:10]}, every {report.issue_stride_h}h. Model trained once before "
        f"the window (seed {report.model_seed}, variant {report.model_variant}) and never "
        "retrained inside it — a deployed system retraining weekly would do somewhat better.",
    )
    return _save(fig, out_dir / "mae_by_horizon.png")


def calibration(report: BacktestReport, out_dir: Path) -> Path:
    """Empirical vs nominal interval coverage, drawn as a verdict.

    The pass band is shaded and the measured value annotated, because this figure
    exists to answer one question — is the interval usable as a safety margin — and a
    reader should not have to compute the answer from the bars.
    """
    if report.calibration is None:
        raise ValueError("report has no calibration section")
    cal = report.calibration

    fig, (ax_cov, ax_bins) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # --- coverage against nominal -------------------------------------
    ax_cov.axhspan(
        cal.nominal - cal.tolerance,
        cal.nominal + cal.tolerance,
        color="#4f6228",
        alpha=0.14,
        label=f"pass band (±{cal.tolerance:.0%})",
    )
    ax_cov.axhline(cal.nominal, color="#4f6228", linestyle="--", linewidth=1.4, label="nominal 80%")
    # Both bars, always: showing only the adjusted figure would hide the defect the
    # adjustment exists to correct.
    labels = ["raw model"] if report.calibration_raw is None else ["raw model", "conformal"]
    values = (
        [cal.coverage]
        if report.calibration_raw is None
        else [report.calibration_raw.coverage, cal.coverage]
    )
    colours = [
        "#c0504d" if abs(value - cal.nominal) > cal.tolerance else "#1f4e79" for value in values
    ]
    ax_cov.bar(labels, values, color=colours, width=0.45)
    for index, value in enumerate(values):
        ax_cov.annotate(
            f"{value:.1%}",
            xy=(index, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=colours[index],
        )
    ax_cov.set_ylim(0, 1.0)
    _style(
        ax_cov,
        title="Interval coverage" + ("  ✔" if cal.passed else "  ✘"),
        xlabel="",
        ylabel="fraction of observations inside the interval",
    )
    ax_cov.legend(frameon=False, fontsize=8, loc="lower right")

    # --- four-bin histogram -------------------------------------------
    order = ["below_q10", "q10_to_q50", "q50_to_q90", "above_q90"]
    pretty = ["< q10", "q10 to q50", "q50 to q90", "> q90"]
    width = 0.38
    positions = range(len(order))
    ax_bins.bar(
        [p - width / 2 for p in positions],
        [cal.bins.get(key, 0.0) for key in order],
        width=width,
        color="#1f4e79",
        label="observed",
    )
    ax_bins.bar(
        [p + width / 2 for p in positions],
        [cal.expected_bins[key] for key in order],
        width=width,
        color="#b0b0b0",
        label="expected",
    )
    ax_bins.set_xticks(list(positions))
    ax_bins.set_xticklabels(pretty)
    _style(
        ax_bins,
        title="Where observations fall (approximate PIT)",
        xlabel="interval band",
        ylabel="fraction of observations",
    )
    ax_bins.legend(frameon=False, fontsize=8)

    _caption(
        fig,
        f"{cal.n:,} forecast/observation pairs. {cal.verdict} "
        "Four bins rather than a true PIT histogram: with three quantiles the full "
        "predictive CDF is unavailable, so this is the honest approximation.",
    )
    return _save(fig, out_dir / "calibration.png")


def render_all(report: BacktestReport, out_dir: Path) -> list[Path]:
    """Both figures RESULTS-CONTRACT §2 requires."""
    return [mae_by_horizon(report, out_dir), calibration(report, out_dir)]
