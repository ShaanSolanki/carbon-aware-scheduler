"""Dump the OpenAPI document (T5.4).

    uv run python scripts/generate_openapi.py > web/openapi.json

Run offline — no server, no database, no trained model. That matters more than it sounds:
a generator that needs a running stack is a generator nobody runs on a fresh checkout, and
the dashboard's typed client would then drift from the API it is supposed to be pinned to.

The output is committed. A pull request that changes a response shape shows the schema diff
next to the code change, which is the moment to notice it.
"""

from __future__ import annotations

import json
import sys

from cas.api.app import schema


def main() -> int:
    # sort_keys so a regeneration produces no spurious diff when FastAPI's internal
    # ordering shifts between versions.
    json.dump(schema(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
