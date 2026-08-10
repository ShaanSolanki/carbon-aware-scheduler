"""`cas submit` — put jobs in, from the command line.

Two ways to use it:

    cas submit job --duration 1h --deadline 9h --cores 4 --mem 8
    cas submit demo

The first is one job. The second submits a spread of realistic workloads in one go, which
is what a demo needs: **the point only becomes visible when jobs differ in slack.** A queue
where everything has twelve hours to play with makes the scheduler look better than it is,
and one where nothing does makes it look useless. The preset below deliberately contains
both, plus a job that will be refused outright.

Submissions go through the HTTP API rather than calling `SubmissionService` directly, so
what is demonstrated is the interface a real caller uses — including the 422 for a job that
can never meet its deadline.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import typer

from cas.core.logging import get_logger
from cas.k8s.annotations import parse_duration

log = get_logger(__name__)

DEFAULT_API = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class Example:
    """One workload in the demo set."""

    ref: str
    what: str
    duration_s: int
    slack_h: float
    cores: float
    mem_gb: float


#: A realistic mix, ordered from most to least slack.
#:
#: These are the five workload classes the project is aimed at (synopsis §3): deferrable
#: batch work with a deadline somebody actually cares about. The last entry is impossible
#: on purpose — a demo that never shows a rejection leaves the audience believing the
#: system accepts anything, and "we refuse work we cannot place" is a property worth
#: showing.
DEMO_SET = (
    Example("demo-ml-training", "ML training run", 3 * 3600, 18.0, 8, 16),
    Example("demo-video-transcode", "Video transcoding batch", 2 * 3600, 12.0, 4, 8),
    Example("demo-etl-nightly", "Nightly ETL", 3600, 8.0, 2, 8),
    Example("demo-db-backup", "Database backup", 3600, 4.0, 2, 4),
    Example("demo-ci-suite", "CI test suite", 1800, 2.0, 4, 8),
    Example("demo-report", "Report generation", 1800, 0.5, 1, 2),
    Example("demo-impossible", "Impossible (deadline before it could finish)", 7200, -1.0, 2, 4),
)


def _post(api: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """POST and return `(status, body)`, treating a 4xx as data rather than an exception.

    A 422 is an expected outcome here — it is one of the things being demonstrated — so it
    must not come back as a traceback.
    """
    request = urllib.request.Request(
        f"{api}/v1/jobs",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except Exception:
            return exc.code, {"detail": exc.reason}
    except urllib.error.URLError as exc:
        raise typer.BadParameter(
            f"could not reach the API at {api} ({exc.reason}). "
            "Start it with: uv run uvicorn cas.api.app:build --factory --port 8000"
        ) from exc


def _submit(
    api: str, *, ref: str, duration_s: int, deadline: datetime, cores: float, mem: float
) -> tuple[int, dict[str, Any]]:
    status, body = _post(
        api,
        {
            "deadline": deadline.isoformat(),
            "duration_est_s": duration_s,
            "cpu_cores": cores,
            "mem_gb": mem,
            "external_ref": ref,
        },
    )
    return status, body


def register(app: typer.Typer) -> None:
    submit_app = typer.Typer(
        name="submit", help="Submit jobs to the scheduler.", no_args_is_help=True
    )

    @submit_app.command("job")
    def job(
        duration: str = typer.Option(..., "--duration", help="How long it runs, e.g. 90m or 2h."),
        deadline: str = typer.Option(
            ..., "--deadline", help="How far ahead the deadline is, e.g. 9h or 2d."
        ),
        cores: float = typer.Option(2.0, "--cores"),
        mem: float = typer.Option(4.0, "--mem", help="Memory in GB."),
        ref: str = typer.Option("cli-job", "--ref", help="Your own identifier for it."),
        api: str = typer.Option(DEFAULT_API, "--api"),
    ) -> None:
        """Submit one job.

        Durations are relative (`9h`) rather than timestamps, because that is how a person
        thinks about a deadline they are setting by hand — and getting an absolute UTC
        timestamp right on a command line, in a demo, in front of people, is a good way to
        submit something for yesterday.
        """
        run_for = parse_duration(duration)
        slack = parse_duration(deadline)
        if run_for is None or slack is None:
            raise typer.BadParameter("durations look like 90m, 2h, 1h30m or 2d")

        status, body = _submit(
            api,
            ref=ref,
            duration_s=int(run_for.total_seconds()),
            deadline=datetime.now(UTC) + slack,
            cores=cores,
            mem=mem,
        )
        _report(ref, status, body)

    @submit_app.command("demo")
    def demo(
        api: str = typer.Option(DEFAULT_API, "--api"),
    ) -> None:
        """Submit the demo set: seven jobs spanning 18 hours of slack down to none.

        Run `cas run local` in another terminal first, or these will sit QUEUED with
        nothing to pick them up.
        """
        now = datetime.now(UTC)
        typer.echo(f"Submitting {len(DEMO_SET)} jobs to {api}\n")

        for example in DEMO_SET:
            deadline = (
                now + timedelta(seconds=example.duration_s) + timedelta(hours=example.slack_h)
            )
            status, body = _submit(
                api,
                ref=example.ref,
                duration_s=example.duration_s,
                deadline=deadline,
                cores=example.cores,
                mem=example.mem_gb,
            )
            typer.echo(f"  {example.what}")
            typer.echo(
                f"    {example.duration_s // 60} min of work, "
                f"{example.slack_h:g}h slack, {example.cores:g} cores"
            )
            _report(example.ref, status, body, indent="    ")
            typer.echo("")

        typer.echo("Now open the dashboard: the deferred queue shows where each one was placed.")

    app.add_typer(submit_app, name="submit")


def _report(ref: str, status: int, body: dict[str, Any], *, indent: str = "") -> None:
    if status == 202:
        bound = body.get("latest_safe_start")
        margin_s = body.get("margin_s")
        typer.echo(f"{indent}accepted — {body.get('state')}  ({ref})")
        if bound:
            # The guard's bound is the number worth showing: it is what makes the deadline
            # guarantee concrete rather than a claim.
            typer.echo(f"{indent}forced dispatch at {bound}" + _margin(margin_s))
        return

    # 422 is a real answer, not a failure of the demo.
    typer.echo(f"{indent}refused ({status}) — {body.get('detail', body)}")
    reason = body.get("reason")
    if reason:
        typer.echo(f"{indent}reason: {reason}")


def _margin(margin_s: object) -> str:
    if not isinstance(margin_s, int):
        return ""
    return f", holding back {margin_s // 60} min of safety margin"
