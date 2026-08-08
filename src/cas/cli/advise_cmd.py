"""`cas advise` (T4.5) — should this job run now, or wait?

The question a CI runner actually asks. Given a deadline and a duration, it answers with
the cleanest window before that deadline, what running now would cost, and whether waiting
is worth it.

**It answers `run` whenever it is unsure.** No forecast, no model, a deadline too close to
move within — every one of those returns "run now". A CI action that blocked a pipeline
because a carbon service was unreachable would be removed from the pipeline the same day,
and rightly so. This has to be the kind of thing you can leave switched on.

Output is JSON on stdout so a shell can parse it, and a one-line human summary on stderr
so a workflow log stays readable. Keeping them on separate streams means
`$(cas advise ...)` is always clean JSON.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from cas.core.logging import configure_logging, get_logger
from cas.core.models import ResourceEstimate
from cas.core.settings import load_settings
from cas.core.timeutil import utcnow
from cas.k8s.annotations import parse_deadline
from cas.schedule.energy import estimate_energy_kwh

log = get_logger(__name__)


def register(app: typer.Typer) -> None:
    app.command("advise")(advise)


def advise(
    deadline: Annotated[str, typer.Option(help="RFC3339 instant, or a duration like '6h'.")] = "6h",
    duration_s: Annotated[int, typer.Option(min=1, help="How long the job takes.")] = 600,
    cpu_cores: Annotated[float, typer.Option(min=0.1)] = 2.0,
    mem_gb: Annotated[float, typer.Option(min=0.1)] = 4.0,
    region: Annotated[str | None, typer.Option(help="Defaults to the configured region.")] = None,
    min_saving_g: Annotated[
        float,
        typer.Option(help="Do not recommend waiting for less than this many gCO2eq."),
    ] = 1.0,
    forecast_file: Annotated[
        Path | None,
        typer.Option(help="Read forecast points from JSON instead of the service."),
    ] = None,
) -> None:
    """Recommend running now or waiting for a cleaner window."""
    configure_logging()
    settings = load_settings()
    now = utcnow()

    resolved = parse_deadline(deadline, now=now)
    if resolved is None:
        _emit(
            {
                "decision": "run",
                "reason": f"deadline {deadline!r} could not be parsed",
            }
        )
        return

    duration_h = duration_s / 3600.0
    energy_kwh = estimate_energy_kwh(
        ResourceEstimate(cpu_cores=cpu_cores, mem_gb=mem_gb), duration_h, settings.energy
    )

    points = _load_points(forecast_file)
    if not points:
        _emit(
            {
                "decision": "run",
                "reason": "no forecast available",
                "energy_kwh": round(energy_kwh, 4),
            }
        )
        return

    latest_start = resolved - timedelta(hours=duration_h)
    candidates = {ts: value for ts, value in points.items() if now <= ts <= latest_start}
    if not candidates:
        _emit(
            {
                "decision": "run",
                "reason": "no window fits before the deadline",
                "deadline": resolved.isoformat(),
                "energy_kwh": round(energy_kwh, 4),
            }
        )
        return

    now_intensity = _nearest(points, now)
    best_ts = min(candidates, key=lambda ts: candidates[ts])
    best_intensity = candidates[best_ts]

    now_gco2 = energy_kwh * now_intensity
    best_gco2 = energy_kwh * best_intensity
    saving = now_gco2 - best_gco2

    # A recommendation to wait has to be worth the wait. Deferring a CI job an hour to save
    # a fraction of a gram is a worse trade than it looks: someone is waiting on that
    # pipeline, and the saving is inside the noise of the estimate that produced it.
    decision = "wait" if saving >= min_saving_g and best_ts > now else "run"

    _emit(
        {
            "decision": decision,
            "region": region or settings.sources.regions[0],
            "deadline": resolved.isoformat(),
            "energy_kwh": round(energy_kwh, 4),
            "now_gco2_kwh": round(now_intensity, 1),
            "now_gco2": round(now_gco2, 2),
            "best_slot": best_ts.isoformat(),
            "best_gco2_kwh": round(best_intensity, 1),
            "best_gco2": round(best_gco2, 2),
            "avoided_gco2": round(saving, 2),
            "wait_minutes": int((best_ts - now).total_seconds() // 60),
        }
    )


def _load_points(path: Path | None) -> dict[datetime, float]:
    """Forecast points, from a file when given.

    A file rather than a live call is what makes this testable and what lets a CI job in a
    network-restricted runner use a forecast fetched in an earlier step. The shape matches
    `GET /v1/forecast`, so the two are interchangeable.
    """
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("advise.forecast_unreadable", path=str(path), error=str(exc))
        return {}

    points: dict[datetime, float] = {}
    for point in payload.get("points", []):
        ts, q50 = point.get("ts"), point.get("q50")
        if isinstance(ts, str) and isinstance(q50, int | float):
            try:
                points[datetime.fromisoformat(ts)] = float(q50)
            except ValueError:
                continue
    return points


def _nearest(points: dict[datetime, float], moment: datetime) -> float:
    return points[min(points, key=lambda ts: abs((ts - moment).total_seconds()))]


def _emit(result: dict[str, Any]) -> None:
    """JSON to stdout, a human line to stderr.

    Separate streams so `$(cas advise ...)` captures parseable JSON and nothing else,
    while a workflow log still reads like a sentence.
    """
    typer.echo(json.dumps(result, sort_keys=True))

    if result["decision"] == "wait":
        summary = (
            f"WAIT {result['wait_minutes']}m for {result['best_gco2_kwh']} gCO2/kWh "
            f"(now {result['now_gco2_kwh']}) — avoids {result['avoided_gco2']} gCO2eq"
        )
    else:
        summary = f"RUN now — {result.get('reason', 'no worthwhile cleaner window')}"
    typer.echo(summary, err=True)
