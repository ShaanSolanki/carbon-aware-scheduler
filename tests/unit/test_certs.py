"""Webhook TLS material (T4.2).

These certificates are the difference between a webhook the API server calls and one it
silently ignores. Under `failurePolicy: Ignore` a TLS mismatch produces **no error
anywhere** — Jobs just stop being deferred — so the properties that would otherwise be
caught in production have to be caught here.
"""

import base64
from datetime import UTC, datetime, timedelta

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.x509.oid import ExtensionOID, NameOID

from cas.k8s.certs import CLOCK_SKEW, VALIDITY_DAYS, generate, service_dns_names

NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)
SERVICE = "cas-webhook"
NAMESPACE = "carbon"


@pytest.fixture(scope="module")
def certs():
    # Module-scoped: RSA keygen is slow and nothing here mutates the result.
    return generate(service=SERVICE, namespace=NAMESPACE, now=NOW)


class TestNames:
    def test_every_in_cluster_spelling_is_covered(self):
        """The API server dials the Service by DNS, and a certificate valid for only one
        spelling fails on the others."""
        assert service_dns_names(SERVICE, NAMESPACE) == [
            "cas-webhook",
            "cas-webhook.carbon",
            "cas-webhook.carbon.svc",
            "cas-webhook.carbon.svc.cluster.local",
        ]

    def test_the_leaf_lists_them_all_as_sans(self, certs):
        cert = x509.load_pem_x509_certificate(certs.server_cert_pem)
        san = cert.extensions.get_extension_for_oid(ExtensionOID.SUBJECT_ALTERNATIVE_NAME)

        assert san.value.get_values_for_type(x509.DNSName) == service_dns_names(SERVICE, NAMESPACE)

    def test_the_common_name_is_the_fully_qualified_form(self, certs):
        # What older clients fall back to when they ignore SANs.
        cert = x509.load_pem_x509_certificate(certs.server_cert_pem)
        common = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value

        assert common == "cas-webhook.carbon.svc.cluster.local"


class TestTrustChain:
    def test_the_leaf_is_signed_by_the_ca(self, certs):
        """The property everything else rests on.

        If it does not hold, the API server rejects the connection and — because the
        webhook config says Ignore — reports nothing at all.
        """
        ca = x509.load_pem_x509_certificate(certs.ca_cert_pem)
        leaf = x509.load_pem_x509_certificate(certs.server_cert_pem)

        assert leaf.issuer == ca.subject
        # Raises if the signature does not verify.
        ca.public_key().verify(
            leaf.signature,
            leaf.tbs_certificate_bytes,
            padding.PKCS1v15(),
            leaf.signature_hash_algorithm,
        )

    def test_the_ca_is_a_ca_and_the_leaf_is_not(self, certs):
        ca = x509.load_pem_x509_certificate(certs.ca_cert_pem)
        leaf = x509.load_pem_x509_certificate(certs.server_cert_pem)

        assert ca.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS).value.ca
        assert not leaf.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS).value.ca

    def test_the_leaf_is_marked_for_server_authentication(self, certs):
        leaf = x509.load_pem_x509_certificate(certs.server_cert_pem)
        eku = leaf.extensions.get_extension_for_oid(ExtensionOID.EXTENDED_KEY_USAGE).value

        assert x509.oid.ExtendedKeyUsageOID.SERVER_AUTH in eku


class TestValidity:
    def test_it_is_backdated_against_clock_skew(self, certs):
        """A few seconds of skew between the API server and this process would otherwise
        make a freshly issued certificate look not-yet-valid — presenting as an opaque TLS
        error minutes after a successful install."""
        leaf = x509.load_pem_x509_certificate(certs.server_cert_pem)

        assert leaf.not_valid_before_utc == NOW - CLOCK_SKEW

    def test_it_expires_a_year_out(self, certs):
        leaf = x509.load_pem_x509_certificate(certs.server_cert_pem)

        assert leaf.not_valid_after_utc == NOW + timedelta(days=VALIDITY_DAYS)


class TestEncodings:
    def test_the_bundle_is_base64_of_the_pem_not_of_the_der(self, certs):
        """The bug this project actually shipped, now pinned.

        `caBundle` is a Go `[]byte`, so YAML carries it base64 — and the bytes inside are
        PEM. Base64-encoded DER is the plausible wrong reading, and the API server's reply
        is `unable to load root certificates: unable to parse bytes as PEM block`, which
        it logs and never raises as an Event. Under `failurePolicy: Ignore` it then fails
        open: Jobs stop being deferred and nothing anywhere reports it. The kind e2e is
        what caught it.
        """
        decoded = base64.b64decode(certs.ca_bundle)

        assert decoded.startswith(b"-----BEGIN CERTIFICATE-----")
        assert decoded == certs.ca_cert_pem
        # And it must round-trip as a certificate, not merely look like text.
        assert x509.load_pem_x509_certificate(decoded).subject == (
            x509.load_pem_x509_certificate(certs.ca_cert_pem).subject
        )

    def test_the_pem_files_are_pem(self, certs):
        assert certs.ca_cert_pem.startswith(b"-----BEGIN CERTIFICATE-----")
        assert certs.server_cert_pem.startswith(b"-----BEGIN CERTIFICATE-----")
        assert certs.server_key_pem.startswith(b"-----BEGIN PRIVATE KEY-----")

    def test_the_keys_are_unencrypted_so_the_pod_can_read_them(self, certs):
        # A passphrase would need to be supplied at startup, which for a Secret-mounted
        # file means storing it beside the key it protects.
        assert serialization.load_pem_private_key(certs.server_key_pem, password=None)
        assert serialization.load_pem_private_key(certs.ca_key_pem, password=None)


class TestFreshness:
    def test_two_installs_produce_different_material(self):
        """Serial numbers and keys must not be reused across installs.

        Two clusters sharing a CA means either one can impersonate the other's webhook.
        """
        first = generate(service=SERVICE, namespace=NAMESPACE, now=NOW)
        second = generate(service=SERVICE, namespace=NAMESPACE, now=NOW)

        assert first.ca_cert_pem != second.ca_cert_pem
        assert first.server_key_pem != second.server_key_pem
