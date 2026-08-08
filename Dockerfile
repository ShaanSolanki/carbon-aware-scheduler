# Two stages: build the environment once, then ship a runtime that carries no build tools.
#
# The wheels for lightgbm, ortools, numpy and scipy make this image large no matter what,
# so the win here is not size — it is that the shipped image has no compiler, no `uv`, and
# no source-control metadata. An image that can build things is an image an attacker can
# build things in.

FROM python:3.11-slim-bookworm AS build

# uv resolves and installs an order of magnitude faster than pip here, and the lockfile is
# what makes the image reproducible: the same commit produces the same dependency set.
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies before source, so editing a Python file does not invalidate the layer that
# took minutes to build.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra k8s

COPY src/ ./src/
COPY migrations/ ./migrations/
COPY alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-editable --extra k8s


FROM python:3.11-slim-bookworm AS runtime

# libgomp is LightGBM's OpenMP runtime. It is not in the slim base, and its absence
# surfaces as an ImportError at model load — long after the image looked fine.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root, and the RBAC in the chart is narrow for the same reason: this process should
# be able to do its job and nothing else.
RUN useradd --create-home --uid 10001 cas
USER cas

WORKDIR /app
COPY --from=build --chown=cas:cas /app/.venv /app/.venv
COPY --from=build --chown=cas:cas /app/migrations /app/migrations
COPY --from=build --chown=cas:cas /app/alembic.ini /app/alembic.ini

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# No CMD. The chart supplies args per component — webhook, scheduler, collector — because
# one image serving several roles is simpler to build, load and version than three.
ENTRYPOINT []
