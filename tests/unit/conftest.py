"""Unit-test isolation from ambient configuration.

`test_settings.py` already passes `_env_file=None` so a developer's `.env` cannot
decide whether tests pass. That was only half the problem: **environment variables
still leak in.** CI sets `CAS_ENV=test` job-wide, which made
`test_defaults_match_the_documented_architecture` fail on the runner while passing
on every developer machine — the exact "works on my machine" gap CONVENTIONS §1
exists to close, arriving from the one direction the local gate cannot see.

So the whole unit suite runs with `CAS_*` cleared. A unit test asserting a
*default* has to be reading the default.

Deliberately not applied to `tests/integration/`: those load real settings on
purpose, because their job is to talk to the infrastructure the environment
describes.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_cas_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every `CAS_*` variable for the duration of each unit test.

    Runs before the test body, so a test that wants a specific value still sets it
    with `monkeypatch.setenv` as before — this only removes what it did not ask for.
    """
    for name in list(os.environ):
        if name.startswith("CAS_"):
            monkeypatch.delenv(name, raising=False)
