"""The five thesis figures (T1.8, RESULTS-CONTRACT §1).

Matplotlib, one consistent style, captioned, 300 dpi, written to
`eval/reports/eda/`. They are committed evidence rather than throwaway plots, which
is why the style lives here in code: a figure regenerated six months from now for
the thesis must look like the one in the review slides.

`region_comparison.png` is described in RESULTS-CONTRACT §1 as *the single most
important motivation figure* — it is what shows that region choice changes the
achievable saving, and therefore why the project's headline number is
region-specific rather than universal.

Every caption states the sample size and the date range it was drawn from. A figure
whose provenance has to be looked up elsewhere is a figure that will eventually be
reused with the wrong caption.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Non-interactive backend, chosen before pyplot is imported: this runs from a CLI
# and in CI, where there is no display and the default backend would fail or hang.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from cas.core.logging import get_logger
from cas.data.eda import DAY_NAMES, MONTH_NAMES, RegionEDA

log = get_logger(__name__)

DPI = 300
FIGSIZE = (9.0, 5.0)

#: One colour per region, applied consistently across every figure so a reader who
#: learns "UK is blue" on one plot is not re-learning it on the next.
REGION_COLOURS = ("#1f4e79", "#c0504d", "#4f6228", "#7030a0", "#e36c09")

#: Faint enough to read values against, visible enough to read them *off*.
GRID_ALPHA = 0.25
GRID_WIDTH = 0.6


def _style(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    # Passed explicitly rather than splatted: `grid`'s second positional parameter
    # is the axis selector, so a `**kwargs` dict lands in the wrong slot.
    ax.grid(visible=True, alpha=GRID_ALPHA, linewidth=GRID_WIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _caption(fig: Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=7.5, style="italic", color="#444444", wrap=True)


def _provenance(eda: RegionEDA) -> str:
    first = (eda.first_period or "?")[:10]
    last = (eda.last_period or "?")[:10]
    return f"{eda.observations:,} settled half-hourly observations, {first} to {last}"


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # `bbox_inches="tight"` would crop the caption's leading space; the explicit
    # bottom margin below leaves room for it instead.
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    log.info("figure.written", path=str(path))
    return path


def daily_curve(eda: RegionEDA, out_dir: Path) -> Path:
    """Mean intensity by hour with an interquartile band.

    The figure the whole project rests on. The band is not decoration: a mean alone
    would imply the swing is dependable, and the IQR is what shows whether an hour is
    *reliably* clean or merely clean on average — a scheduler acting on the mean of a
    wide-spread hour is gambling.
    """
    hours = [stat.hour for stat in eda.by_hour]
    means = [stat.mean for stat in eda.by_hour]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.fill_between(
        hours,
        [stat.p25 for stat in eda.by_hour],
        [stat.p75 for stat in eda.by_hour],
        color=REGION_COLOURS[0],
        alpha=0.18,
        label="interquartile range",
    )
    ax.plot(hours, means, color=REGION_COLOURS[0], linewidth=2.0, label="mean")

    if eda.swing is not None:
        ax.axvline(eda.swing.max_hour, color="#c0504d", linestyle="--", linewidth=1.0)
        ax.axvline(eda.swing.min_hour, color="#4f6228", linestyle="--", linewidth=1.0)
        # Bottom-left, clear of the legend at top-left. The two overlapped in the
        # first render, which is the kind of thing that only shows up on the real
        # data — the annotation's position depends on the axis range.
        ax.annotate(
            f"{eda.swing.ratio:.2f}x max/min hourly mean",
            xy=(0.02, 0.04),
            xycoords="axes fraction",
            fontsize=10,
            fontweight="bold",
            color="#1f4e79",
        )

    _style(
        ax,
        title=f"Carbon intensity by hour of day — {eda.region}",
        xlabel="Hour of day (UTC)",
        ylabel="gCO₂eq/kWh",
    )
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False, fontsize=9)

    caption = _provenance(eda)
    if eda.swing is not None:
        caption += f". Max/min hourly mean ratio: {eda.swing.ratio:.2f}x."
    if eda.within_day is not None:
        # Stated on the figure because the mean curve visibly understates what a
        # scheduler can exploit: the IQR band is far wider than the gap between the
        # two dashed lines.
        caption += (
            f" Median WITHIN-DAY swing (max/min period, complete days): "
            f"{eda.within_day.median:.2f}x over {eda.within_day.days:,} days."
        )
    _caption(fig, caption)
    return _save(fig, out_dir / f"daily_curve_{eda.region}.png")


def weekly_curve(eda: RegionEDA, out_dir: Path) -> Path:
    """Mean intensity by day of week — the justification for calendar features."""
    labels = [day for day in DAY_NAMES if day in eda.by_weekday]
    values = [eda.by_weekday[day] for day in labels]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    # Weekends coloured differently because that is the split the seasonal profile
    # buckets on (T1.6); if the bars do not differ, that bucketing is unjustified.
    colours = ["#c0504d" if day in ("Sat", "Sun") else REGION_COLOURS[0] for day in labels]
    ax.bar(labels, values, color=colours, width=0.62)

    if values:
        ax.set_ylim(min(values) * 0.92, max(values) * 1.05)
    _style(
        ax,
        title=f"Carbon intensity by day of week — {eda.region}",
        xlabel="Day of week",
        ylabel="Mean gCO₂eq/kWh",
    )
    _caption(fig, f"{_provenance(eda)}. Weekend bars in red.")
    return _save(fig, out_dir / f"weekly_curve_{eda.region}.png")


def seasonal(eda: RegionEDA, out_dir: Path) -> Path:
    """Monthly means — why a static cron window fails.

    If the cleanest hour moved across the year, a fixed "run at 3am" rule would be
    right in one season and wrong in another, which is the argument for forecasting
    rather than scheduling by habit.
    """
    labels = [month for month in MONTH_NAMES if month in eda.by_month]
    values = [eda.by_month[month] for month in labels]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(labels, values, color=REGION_COLOURS[0], marker="o", linewidth=1.8, markersize=5)
    ax.fill_between(
        range(len(labels)),
        values,
        min(values) * 0.9 if values else 0,
        alpha=0.12,
        color=REGION_COLOURS[0],
    )

    _style(
        ax,
        title=f"Carbon intensity by month — {eda.region}",
        xlabel="Month",
        ylabel="Mean gCO₂eq/kWh",
    )
    spread = f"{max(values) / min(values):.2f}x" if values and min(values) > 0 else "n/a"
    _caption(fig, f"{_provenance(eda)}. Seasonal max/min ratio: {spread}.")
    return _save(fig, out_dir / f"seasonal_{eda.region}.png")


def region_comparison(results: list[RegionEDA], out_dir: Path) -> Path:
    """Daily curves for every region, overlaid.

    RESULTS-CONTRACT §1 calls this the single most important motivation figure: it is
    what shows that the achievable saving depends on which grid you are on, and
    therefore that the headline number is region-specific rather than universal.

    Drawn even with one region — an honest figure of one line is better than a
    missing artifact, and it says plainly that only one region has data.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for index, eda in enumerate(results):
        if not eda.by_hour:
            continue
        colour = REGION_COLOURS[index % len(REGION_COLOURS)]
        label = eda.region
        if eda.swing is not None:
            label += f" ({eda.swing.ratio:.2f}x)"
        ax.plot(
            [stat.hour for stat in eda.by_hour],
            [stat.mean for stat in eda.by_hour],
            color=colour,
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label=label,
        )

    _style(
        ax,
        title="Carbon intensity by hour of day — region comparison",
        xlabel="Hour of day (UTC)",
        ylabel="Mean gCO₂eq/kWh",
    )
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False, fontsize=9, title="region (max/min swing)", title_fontsize=9)

    if len(results) == 1:
        note = (
            f"Only {results[0].region} has stored history — this figure needs a second "
            "region before it can make its point (blocker B2)."
        )
    else:
        note = "Steeper curves offer a carbon-aware scheduler more to work with."
    _caption(fig, note)
    return _save(fig, out_dir / "region_comparison.png")


def render_all(results: list[RegionEDA], out_dir: Path) -> list[Path]:
    """Every figure RESULTS-CONTRACT §1 requires, for every region with data."""
    written: list[Path] = []
    for eda in results:
        if not eda.by_hour:
            log.warning("figure.skipped_empty_region", region=eda.region)
            continue
        written.append(daily_curve(eda, out_dir))
        written.append(weekly_curve(eda, out_dir))
        written.append(seasonal(eda, out_dir))
    if any(eda.by_hour for eda in results):
        written.append(region_comparison([e for e in results if e.by_hour], out_dir))
    return written
