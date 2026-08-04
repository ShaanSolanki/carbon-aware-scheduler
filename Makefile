# Carbon-Aware Compute Scheduler — task runner.
#
# `make check` is the gate. CI runs the identical target, so there is no
# "works locally" gap (CONVENTIONS §1).
#
# Recipes are deliberately one command per line: GNU make runs each line in its
# own shell and stops at the first failure, which is the behaviour we want, and
# it keeps the file working under both cmd.exe (Windows) and sh (Linux/CI).

# --project-directory pins the project root to the repo root, so compose reads
# the `.env` that lives beside this Makefile. Without it, compose would look for
# `.env` next to the compose file (in deploy/) and silently fall back to the
# built-in defaults instead of the operator's configuration.
COMPOSE = docker compose -f deploy/docker-compose.yml --project-directory .

.PHONY: install check lint fmt types test cov up down logs ps migrate downgrade \
        migrate-roundtrip bench clean

## install — create the 3.11 venv and sync locked dependencies
install:
	uv sync --all-groups

## check — THE GATE. All four must pass before any commit (CONVENTIONS §1).
check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src
	uv run pytest

lint:
	uv run ruff check .

## fmt — the only sanctioned way to format; never hand-format
fmt:
	uv run ruff format .
	uv run ruff check --fix .

types:
	uv run mypy src

## test — unit + property only; integration/e2e need infra up
test:
	uv run pytest -m "not integration and not e2e"

## cov — coverage gates per CONVENTIONS §5.
## Overall floor (70%) comes from pyproject. The two modules whose correctness the
## thesis actually claims are held to 85% separately, because coverage.py has no
## per-module threshold and a single global number would let them rot behind a
## well-tested rest-of-codebase.
cov:
	uv run pytest --cov --cov-report=term-missing --cov-report=xml
	uv run coverage report --include="src/cas/schedule/*" --fail-under=85
	uv run coverage report --include="src/cas/attribution/*" --fail-under=85

## up — bring up Postgres/TimescaleDB + Redis (T0.3)
up:
	$(COMPOSE) --profile infra up -d

down:
	$(COMPOSE) --profile infra down

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

## migrate — apply all migrations to head (T0.4)
migrate:
	uv run alembic upgrade head

downgrade:
	uv run alembic downgrade -1

## migrate-roundtrip — prove the schema can be torn down and rebuilt (T0.4 DoD).
## Lives here rather than in pytest because it drops every table, which would
## destroy the schema the rest of the suite runs against. CI calls it directly.
## DESTRUCTIVE: wipes the database it points at.
migrate-roundtrip:
	uv run alembic upgrade head
	uv run alembic downgrade base
	uv run alembic upgrade head

## bench — solver performance benchmark; result is committed evidence (T3.8)
bench:
	uv run python -m cas.schedule.bench --jobs 500 --out eval/reports/bench/solver.json

clean:
	uv run python -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
