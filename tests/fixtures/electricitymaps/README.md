# Electricity Maps fixtures — HAND-AUTHORED, NOT RECORDED

Same caveat as `../eia/README.md`, same decision record (**D-016**). No
Electricity Maps token existed when the adapter was written (blocker B9), so these
payloads come from the published v3 documentation, not from a live response.

What the tests here prove is ours to prove: tier detection (a 403 must downgrade
capability rather than burn a retry budget), the refusal to serve a partial
history on a free-tier key, and the emission-factor-basis guard. What they cannot
prove is that the upstream really answers this way.

If a token appears, record real payloads before trusting the adapter — and check
the `emissionFactorType` field in particular. Our UK and EIA intensities are both
lifecycle figures; a zone answering with direct-only factors would make a
cross-region results table compare two different quantities.

The token travels in the `auth-token` **header**, never a query parameter, so no
fixture or recorded URL can carry it.
