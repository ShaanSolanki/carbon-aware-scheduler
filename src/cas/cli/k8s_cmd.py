"""`cas k8s gen-certs` (T4.4).

Issues the webhook's TLS material and prints the `caBundle` the chart needs.

**Why this is a CLI step rather than Helm's `genCA`.** Helm's certificate functions run at
template time, so they produce *fresh* material on every `helm upgrade` — the Secret
changes, the running webhook keeps serving the old certificate, and the API server starts
rejecting it. Under `failurePolicy: Ignore` that failure is completely silent: Jobs simply
stop being deferred, with nothing logged anywhere. The usual workaround is a `lookup`
guard, which does not work under `helm template` or `--dry-run`.

Generating once, explicitly, and passing the bundle in is boring and inspectable. The
operator can see exactly what was issued, `bootstrap.sh` runs it as one line, and an
upgrade reuses whatever is already there because nothing regenerates behind anyone's back.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Annotated

import typer

from cas.k8s.certs import generate

DEFAULT_OUT = Path("deploy/kind/.certs")


def register(app: typer.Typer) -> None:
    k8s_app = typer.Typer(
        name="k8s", help="Kubernetes install helpers (Phase 4).", no_args_is_help=True
    )
    k8s_app.command("gen-certs")(gen_certs)
    app.add_typer(k8s_app, name="k8s")


def gen_certs(
    service: Annotated[str, typer.Option(help="Webhook Service name.")] = "cas-webhook",
    namespace: Annotated[str, typer.Option(help="Namespace the Service lives in.")] = "cas",
    out: Annotated[Path, typer.Option(help="Directory to write the PEM files into.")] = DEFAULT_OUT,
    bundle_only: Annotated[
        bool, typer.Option(help="Print only the base64 caBundle, for --set.")
    ] = False,
) -> None:
    """Write `tls.crt`, `tls.key` and `ca.crt`, and print the base64-encoded CA bundle.

    The bundle goes on stdout **alone** when `--bundle-only` is set, so a script can do
    `--set webhook.caBundle="$(cas k8s gen-certs --bundle-only)"` without stripping
    anything.
    """
    certs = generate(service=service, namespace=namespace)
    bundle = base64.b64encode(certs.ca_bundle_der).decode()

    out.mkdir(parents=True, exist_ok=True)
    # 0600 would be better, but these are written on a developer machine for a kind
    # cluster and Windows does not honour POSIX modes. The directory is gitignored; the
    # thesis should not imply this is a production key-management story.
    (out / "tls.crt").write_bytes(certs.server_cert_pem)
    (out / "tls.key").write_bytes(certs.server_key_pem)
    (out / "ca.crt").write_bytes(certs.ca_cert_pem)

    if bundle_only:
        typer.echo(bundle)
        return

    typer.echo(f"wrote tls.crt, tls.key, ca.crt to {out}")
    typer.echo(f"service: {service}.{namespace}.svc")
    typer.echo("caBundle (base64 DER):")
    typer.echo(bundle)
