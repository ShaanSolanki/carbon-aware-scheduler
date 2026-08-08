"""Self-signed CA and serving certificate for the webhook (T4.2, ARCHITECTURE §9).

The Kubernetes API server will only talk to a mutating webhook over TLS, and it validates
the certificate against the `caBundle` in the `MutatingWebhookConfiguration`. So the
install needs a CA, a leaf signed by it, and the CA's DER bytes to paste into the config —
all three generated together, because a mismatch between them fails at exactly the wrong
moment: the API server silently stops calling the webhook, and under `failurePolicy:
Ignore` nothing anywhere reports an error. Jobs simply stop being deferred.

**Self-signed on purpose.** cert-manager is the production answer, but it is another
operator to install, and this project's deployment story has to be a single
`helm install` on a fresh kind cluster (T4.4). A CA generated at install time, held in a
Secret, and referenced by the webhook config is the smallest thing that is actually
correct. The thesis should say so rather than implying a production PKI.

Certificates are generated at install and last a year. There is no rotation here, and
that is a stated limitation rather than an oversight — rotation needs a controller
watching expiry, which is Phase 4 scope this project does not claim.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from cas.core.logging import get_logger

log = get_logger(__name__)

#: A year. Long enough that a thesis demo never trips over it, short enough to be a
#: defensible default rather than a certificate that outlives the cluster.
VALIDITY_DAYS = 365

#: Backdated so a small clock skew between the API server and this process cannot make a
#: freshly issued certificate look not-yet-valid — a failure that presents as an opaque
#: TLS error minutes after install.
CLOCK_SKEW = timedelta(minutes=5)

KEY_SIZE = 2048


@dataclass(frozen=True)
class WebhookCerts:
    """Everything an install needs, in the encodings each consumer wants.

    `ca_bundle` is what goes into the `MutatingWebhookConfiguration`. It is
    **base64-encoded PEM** — the field is a Go `[]byte`, so YAML/JSON carries it base64,
    and the bytes inside are the PEM text.

    That is worth stating because the plausible alternative is wrong, and wrongly *silent*:
    base64-encoded DER also looks like a sensible reading of "an encoded certificate", and
    the API server's reply is `unable to load root certificates: unable to parse bytes as
    PEM block` — logged only by the API server, never surfaced as an Event, and under
    `failurePolicy: Ignore` it simply fails open. Jobs stop being deferred and nothing
    anywhere says why. This project shipped that bug and the kind e2e is what found it.
    """

    ca_cert_pem: bytes
    ca_key_pem: bytes
    server_cert_pem: bytes
    server_key_pem: bytes
    #: base64(PEM), ready to paste into `clientConfig.caBundle`.
    ca_bundle: str


def generate(
    *,
    service: str,
    namespace: str,
    now: datetime | None = None,
    validity_days: int = VALIDITY_DAYS,
) -> WebhookCerts:
    """Issue a CA and a serving certificate for `service.namespace.svc`.

    The leaf carries every in-cluster name the API server might dial, because it dials by
    the Service DNS name and a certificate valid for only one spelling of it fails on the
    others.
    """
    moment = now or datetime.now(UTC)
    not_before = moment - CLOCK_SKEW
    not_after = moment + timedelta(days=validity_days)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=KEY_SIZE)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "carbon-aware-scheduler-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    server_key = rsa.generate_private_key(public_exponent=65537, key_size=KEY_SIZE)
    dns_names = service_dns_names(service, namespace)
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, dns_names[-1])]))
        .issuer_name(ca_name)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(name) for name in dns_names]),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )

    log.info(
        "webhook.certs_generated",
        service=service,
        namespace=namespace,
        dns_names=dns_names,
        not_after=not_after.isoformat(),
    )

    ca_pem = ca_cert.public_bytes(serialization.Encoding.PEM)
    return WebhookCerts(
        ca_cert_pem=ca_pem,
        ca_key_pem=ca_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ),
        server_cert_pem=server_cert.public_bytes(serialization.Encoding.PEM),
        server_key_pem=server_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ),
        # base64 of the PEM. Not of the DER — see the note on `WebhookCerts`.
        ca_bundle=base64.b64encode(ca_pem).decode(),
    )


def service_dns_names(service: str, namespace: str) -> list[str]:
    """Every name the API server might use to reach the webhook Service.

    Ordered shortest to longest so the fully-qualified form ends up as the Common Name,
    which is what older clients fall back to when they ignore SANs.
    """
    return [
        service,
        f"{service}.{namespace}",
        f"{service}.{namespace}.svc",
        f"{service}.{namespace}.svc.cluster.local",
    ]
