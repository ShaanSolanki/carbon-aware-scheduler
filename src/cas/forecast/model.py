"""LightGBM quantile models and their artifacts (T2.3, M2).

Three models per variant — alpha = 0.1, 0.5, 0.9 — with **horizon as a feature** rather
than a model per horizon. One model set sees every horizon's data, which matters when
the dataset is a few hundred thousand rows rather than millions: splitting it 48 ways
would leave each model with a thin slice of an already modest sample. If 48h error
turns out materially worse than 6h in a way separate models would fix, the prompt
allows horizon buckets — that becomes a DECISIONS entry, not a silent change.

**q10 and q90 are not decoration.** ARCHITECTURE §7 derives the Deadline Safety
Guard's margin from the quantile spread, so the interval is a safety input. That is
why T2.4 treats calibration as a correctness gate rather than a metric: an interval
covering 55% of observations makes the guard's margin systematically too small, and
the zero-violation guarantee would then be resting on the `MIN_MARGIN` floor rather
than on the model.

**Reproducibility is asserted, not intended.** The DoD is that the same seed and the
same data produce byte-identical model files, and it is checked by hashing them.
Every knob that could introduce nondeterminism is pinned: `deterministic=True`,
`force_row_wise=True` (LightGBM's row/column decision is otherwise made from
available thread count), and single-threaded training. Single-threaded costs wall
clock and buys a number the thesis can stand behind — a result nobody can reproduce
is not a result.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow
from cas.forecast.dataset import Dataset
from cas.forecast.features import FEATURE_NAMES

log = get_logger(__name__)

#: The quantiles trained. 0.5 is the point forecast the scheduler optimises against;
#: 0.1/0.9 bracket it at a nominal 80%, which is what the guard's margin is built on.
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)

#: Model variants. `full` uses weather; `no_weather` is the degradation path (T2.5)
#: and doubles as the pessimistic bound for the perfect-weather problem (D-024).
VARIANT_FULL = "full"
VARIANT_NO_WEATHER = "no_weather"

#: Hyperparameters. Modest depth and a low learning rate with many rounds: the dataset
#: is a few hundred thousand correlated rows, and a deeper model would memorise
#: individual days rather than learn the shape.
BASE_PARAMS: dict[str, Any] = {
    "objective": "quantile",
    "metric": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "verbosity": -1,
    # --- determinism, all three required together ---
    "deterministic": True,
    # LightGBM otherwise picks row-wise or column-wise from the available thread
    # count, and the two produce different trees.
    "force_row_wise": True,
    "num_threads": 1,
}

DEFAULT_NUM_ROUNDS = 600
DEFAULT_EARLY_STOPPING = 50

#: Fraction of the (chronologically ordered) training data held back for early
#: stopping. A chronological tail, never a random split: a random validation set for a
#: time series shares days with training and reports an error the model will never see.
DEFAULT_VALIDATION_TAIL = 0.15


@dataclass
class ModelMetadata:
    """Everything needed to reproduce a model artifact.

    CONVENTIONS §10.1: no number in the thesis without a committed, seeded run behind
    it. This is that run, written next to the model it produced.
    """

    region: str
    variant: str
    seed: int
    quantiles: list[float]
    feature_names: list[str]
    train_start: str
    train_end: str
    rows: int
    validation_rows: int
    num_rounds: int
    best_iterations: dict[str, int]
    params: dict[str, Any]
    git_sha: str | None
    created_at: str
    #: SHA-256 of each model file, so the reproducibility claim is checkable after the
    #: fact rather than only at training time.
    file_sha256: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


@dataclass
class QuantileModels:
    """A trained set, ready to be written out or wrapped for prediction.

    Deliberately has no `predict`: prediction needs timestamps attached to the rows,
    and that belongs with the thing that built the features. `ForecastModel` (T2.5)
    is where the two meet.
    """

    region: str
    variant: str
    boosters: dict[float, lgb.Booster]
    metadata: ModelMetadata

    def quantile_predictions(self, rows: list[list[float]]) -> dict[float, list[float]]:
        """Raw per-quantile output, in the row order given.

        Returns the quantiles separately rather than assembling `Prediction` objects,
        because the backtest wants columns and the service wants rows.
        """
        matrix = as_matrix(rows)
        return {
            alpha: [float(value) for value in np.asarray(booster.predict(matrix)).ravel()]
            for alpha, booster in sorted(self.boosters.items())
        }


def train(
    dataset: Dataset,
    *,
    seed: int,
    variant: str = VARIANT_FULL,
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    early_stopping: int = DEFAULT_EARLY_STOPPING,
    validation_tail: float = DEFAULT_VALIDATION_TAIL,
) -> QuantileModels:
    """Train one model per quantile on `dataset`.

    The split is **chronological**: the last `validation_tail` of issue times becomes
    the early-stopping set. A random split would let the model early-stop against days
    it had already trained on, which reports an optimistic error and picks the wrong
    number of rounds.
    """
    if not dataset.rows:
        raise ValueError("cannot train on an empty dataset")
    if tuple(dataset.feature_names) != FEATURE_NAMES:
        # The artifact is bound to the column order; a mismatch would train a model
        # whose columns mean something different at inference.
        raise ValueError(
            f"dataset feature order does not match FEATURE_NAMES: "
            f"{dataset.feature_names} != {FEATURE_NAMES}"
        )

    train_rows, train_labels, valid_rows, valid_labels = _chronological_split(
        dataset, validation_tail
    )
    log.info(
        "model.training",
        region=dataset.region,
        variant=variant,
        seed=seed,
        train_rows=len(train_rows),
        valid_rows=len(valid_rows),
    )

    # LightGBM wants a numeric matrix; a list of lists is rejected outright, and NaN
    # has to survive the conversion because it is how missing features are encoded.
    train_matrix = as_matrix(train_rows)
    valid_matrix = as_matrix(valid_rows)
    train_target = np.asarray(train_labels, dtype=np.float64)
    valid_target = np.asarray(valid_labels, dtype=np.float64)

    boosters: dict[float, lgb.Booster] = {}
    best_iterations: dict[str, int] = {}
    for alpha in QUANTILES:
        params = {**BASE_PARAMS, "alpha": alpha, "seed": seed, "feature_pre_filter": False}
        train_set = lgb.Dataset(
            train_matrix, label=train_target, feature_name=list(FEATURE_NAMES), params=params
        )
        valid_set = lgb.Dataset(
            valid_matrix,
            label=valid_target,
            reference=train_set,
            feature_name=list(FEATURE_NAMES),
        )
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=num_rounds,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        boosters[alpha] = booster
        best_iterations[_alpha_key(alpha)] = int(booster.best_iteration or num_rounds)
        log.info(
            "model.quantile_trained",
            region=dataset.region,
            alpha=alpha,
            best_iteration=best_iterations[_alpha_key(alpha)],
        )

    span = dataset.span
    metadata = ModelMetadata(
        region=dataset.region,
        variant=variant,
        seed=seed,
        quantiles=list(QUANTILES),
        feature_names=list(FEATURE_NAMES),
        train_start=span[0].isoformat() if span else "",
        train_end=span[1].isoformat() if span else "",
        rows=len(train_rows),
        validation_rows=len(valid_rows),
        num_rounds=num_rounds,
        best_iterations=best_iterations,
        params={key: value for key, value in BASE_PARAMS.items()},
        git_sha=_git_sha(),
        created_at=utcnow().isoformat(),
    )
    return QuantileModels(
        region=dataset.region, variant=variant, boosters=boosters, metadata=metadata
    )


def save(models: QuantileModels, root: Path, version: str) -> Path:
    """Write `models/<region>/<variant>/<version>/` and return the directory.

    Model files are written before the metadata, and the metadata records their
    hashes — so `metadata.json` can only describe files that already exist, and the
    reproducibility claim is verifiable long after the training run.
    """
    directory = root / models.region / models.variant / version
    directory.mkdir(parents=True, exist_ok=True)

    hashes: dict[str, str] = {}
    for alpha, booster in sorted(models.boosters.items()):
        path = directory / f"{_alpha_key(alpha)}.txt"
        booster.save_model(str(path), num_iteration=booster.best_iteration or None)
        hashes[path.name] = _sha256(path)

    models.metadata.file_sha256 = hashes
    (directory / "metadata.json").write_text(
        models.metadata.to_json(), encoding="utf-8", newline="\n"
    )

    log.info(
        "model.saved",
        region=models.region,
        variant=models.variant,
        version=version,
        path=str(directory),
        files=sorted(hashes),
    )
    return directory


def load(directory: Path) -> tuple[dict[float, lgb.Booster], ModelMetadata]:
    """Load a saved set and verify its files still hash to what was recorded.

    The hash check is the point: a silently corrupted or hand-edited model would
    otherwise produce predictions that look plausible, and every number downstream
    would inherit the problem.
    """
    metadata_path = directory / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"no metadata.json in {directory}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata = ModelMetadata(**payload)

    if list(metadata.feature_names) != list(FEATURE_NAMES):
        raise ValueError(
            f"model in {directory} was trained on a different feature set; "
            "predictions would come from misaligned columns"
        )

    boosters: dict[float, lgb.Booster] = {}
    for alpha in metadata.quantiles:
        path = directory / f"{_alpha_key(alpha)}.txt"
        recorded = metadata.file_sha256.get(path.name)
        actual = _sha256(path)
        if recorded is not None and recorded != actual:
            raise ValueError(
                f"{path.name} does not match the hash recorded at training time "
                f"({actual[:12]} != {recorded[:12]}); the artifact has changed"
            )
        boosters[float(alpha)] = lgb.Booster(model_file=str(path))
    return boosters, metadata


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _chronological_split(
    dataset: Dataset, tail: float
) -> tuple[list[list[float]], list[float], list[list[float]], list[float]]:
    """Split by **issue time**, not by row.

    Splitting by row would put two targets from the same issue on opposite sides of
    the boundary, and they share every history feature — so the validation set would
    contain rows the model had effectively already seen.
    """
    if not 0.0 < tail < 1.0:
        raise ValueError(f"validation_tail must be in (0, 1), got {tail}")

    issues = sorted(set(dataset.issued_at))
    if len(issues) < 2:
        raise ValueError("need at least two distinct issue times to split chronologically")
    cut_index = max(1, int(len(issues) * (1.0 - tail)))
    cutoff = issues[cut_index]

    train_rows: list[list[float]] = []
    train_labels: list[float] = []
    valid_rows: list[list[float]] = []
    valid_labels: list[float] = []
    for row, label, issued in zip(dataset.rows, dataset.labels, dataset.issued_at, strict=True):
        if issued < cutoff:
            train_rows.append(row)
            train_labels.append(label)
        else:
            valid_rows.append(row)
            valid_labels.append(label)

    if not valid_rows:
        raise ValueError("chronological split produced an empty validation set")
    return train_rows, train_labels, valid_rows, valid_labels


def as_matrix(rows: list[list[float]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Feature rows as a float64 matrix.

    `float64` explicitly: NaN is how a missing feature is encoded (T2.1), and an
    integer dtype would either fail or coerce it into something meaningful-looking.
    """
    return np.asarray(rows, dtype=np.float64)


def _alpha_key(alpha: float) -> str:
    """`0.1 -> q10`. Stable file names, independent of float formatting."""
    return f"q{round(alpha * 100)}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str | None:
    """The commit the model was trained from, or None outside a repository.

    Recorded so a reported number can be traced to the code that produced it. None
    rather than a crash: training from a tarball is legitimate, it just cannot be
    traced as precisely.
    """
    try:
        # Fixed argv, no shell, no user input — nothing here comes from a caller.
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def version_for(created_at: datetime, seed: int) -> str:
    """A version string that sorts chronologically and names its seed.

    `20260805T1530-seed42`. Sortable, so `latest` is unambiguous, and self-describing,
    so a directory listing answers "which seed was this?" without opening a file.
    """
    return f"{created_at.strftime('%Y%m%dT%H%M')}-seed{seed}"
