"""Model training, artifacts, and the reproducibility DoD (T2.3).

`TestReproducibility` is the DoD: the same seed and the same data must produce
**byte-identical** model files. CONVENTIONS §10.1 says no number reaches the thesis
without a committed, seeded run behind it — and a "seeded" run that quietly differs
between invocations makes that guarantee worthless.

A synthetic dataset rather than the database: training twice is the whole test, so it
has to be fast, and the property being checked is about determinism rather than about
data. The real training run is exercised by `cas train` in the integration suite.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

from cas.forecast.dataset import Dataset
from cas.forecast.features import FEATURE_NAMES
from cas.forecast.model import (
    QUANTILES,
    VARIANT_FULL,
    VARIANT_NO_WEATHER,
    load,
    save,
    train,
    version_for,
)

BASE = datetime(2026, 1, 1, tzinfo=UTC)

#: Enough issue times for a chronological split and enough rows for LightGBM's
#: `min_data_in_leaf` to be satisfiable.
ISSUES = 120
TARGETS_PER_ISSUE = 8


def synthetic_dataset(*, region: str = "UK", noise: float = 0.0) -> Dataset:
    """A learnable dataset with a real daily shape.

    The label depends on the target hour, so the model has something to find; without
    that, every quantile would collapse to the same constant and a byte-comparison
    would pass for the wrong reason.
    """
    dataset = Dataset(region=region)
    for issue_index in range(ISSUES):
        issued = BASE + timedelta(hours=3 * issue_index)
        for horizon in range(1, TARGETS_PER_ISSUE + 1):
            target = issued + timedelta(hours=horizon * 6)
            # A deterministic pseudo-signal: hour-of-day plus a horizon penalty.
            label = 100.0 + 40.0 * ((target.hour % 12) / 12.0) + horizon * 0.5
            if noise:
                label += noise * ((issue_index * 7 + horizon * 13) % 11 - 5)

            row = []
            for name in FEATURE_NAMES:
                if name == "horizon_h":
                    row.append(float(horizon * 6))
                elif name == "hour_sin":
                    row.append(float(target.hour) / 24.0)
                elif name.startswith("lag_"):
                    row.append(label - 5.0)
                elif name.startswith("roll_"):
                    row.append(label)
                else:
                    row.append(float(target.weekday()))

            dataset.rows.append(row)
            dataset.labels.append(label)
            dataset.issued_at.append(issued)
            dataset.target_ts.append(target)
    return dataset


class TestReproducibility:
    """**The DoD.** Same seed, same data, byte-identical artifacts."""

    def test_the_same_seed_produces_byte_identical_model_files(self, tmp_path):
        """The claim CONVENTIONS §10.1 rests on.

        A "seeded" run that differs between invocations means no reported number can
        be reproduced, and the thesis' central honesty guarantee is empty. Checked by
        hashing the files, not by comparing metrics — two runs can score identically
        and still differ.
        """
        dataset = synthetic_dataset()

        first = save(train(dataset, seed=42), tmp_path, "run-a")
        second = save(train(dataset, seed=42), tmp_path, "run-b")

        for alpha in QUANTILES:
            name = f"q{round(alpha * 100)}.txt"
            assert (first / name).read_bytes() == (second / name).read_bytes(), name

    def test_a_different_seed_produces_different_files(self):
        """The control.

        Without it, a training path that ignored the seed entirely — or produced a
        degenerate constant model — would pass the test above.
        """
        dataset = synthetic_dataset(noise=3.0)

        a = train(dataset, seed=42)
        b = train(dataset, seed=1337)

        # Bagging is seeded, so the trees must differ somewhere.
        assert a.boosters[0.5].model_to_string() != b.boosters[0.5].model_to_string()

    def test_the_recorded_hashes_match_the_files_on_disk(self, tmp_path):
        directory = save(train(synthetic_dataset(), seed=42), tmp_path, "v1")

        payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

        assert set(payload["file_sha256"]) == {"q10.txt", "q50.txt", "q90.txt"}
        # `load` re-hashes and raises on a mismatch; getting here proves they agree.
        boosters, metadata = load(directory)
        assert set(boosters) == set(QUANTILES)
        assert metadata.seed == 42

    def test_a_tampered_model_file_is_refused_on_load(self, tmp_path):
        """A silently corrupted artifact would predict plausible nonsense.

        Every number downstream would inherit the problem with nothing looking
        broken, which is why the hash is verified on load rather than only recorded.
        """
        directory = save(train(synthetic_dataset(), seed=42), tmp_path, "v1")
        path = directory / "q50.txt"
        path.write_text(path.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")

        with pytest.raises(ValueError, match="does not match the hash"):
            load(directory)


class TestMetadata:
    """Everything needed to trace a number back to the run that produced it."""

    def test_it_records_the_provenance_the_thesis_needs(self, tmp_path):
        directory = save(train(synthetic_dataset(), seed=7), tmp_path, "v1")

        payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

        assert payload["seed"] == 7
        assert payload["quantiles"] == list(QUANTILES)
        assert payload["feature_names"] == list(FEATURE_NAMES)
        assert payload["train_start"] and payload["train_end"]
        assert payload["rows"] > 0
        assert payload["validation_rows"] > 0
        assert "learning_rate" in payload["params"]
        assert payload["created_at"]

    def test_the_git_sha_is_captured_when_available(self, tmp_path):
        # Traces a reported number to the code that produced it. None is acceptable
        # outside a repository; a wrong value would not be.
        directory = save(train(synthetic_dataset(), seed=42), tmp_path, "v1")

        payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        sha = payload["git_sha"]

        assert sha is None or len(sha) == 40

    def test_the_variant_is_recorded_so_the_two_cannot_be_confused(self, tmp_path):
        """`full` and `no_weather` differ in accuracy, not in shape.

        Both take the same feature vector — `no_weather` simply gets NaN for the
        weather columns — so nothing about a model file reveals which it is. The
        metadata is the only thing that does, and T2.5's fallback depends on telling
        them apart.
        """
        dataset = synthetic_dataset()

        full = save(train(dataset, seed=42, variant=VARIANT_FULL), tmp_path, "v1")
        degraded = save(train(dataset, seed=42, variant=VARIANT_NO_WEATHER), tmp_path, "v1")

        assert full != degraded  # different directories
        assert json.loads((full / "metadata.json").read_text())["variant"] == VARIANT_FULL
        assert json.loads((degraded / "metadata.json").read_text())["variant"] == VARIANT_NO_WEATHER


class TestChronologicalSplit:
    def test_the_validation_set_is_a_time_tail_not_a_random_sample(self):
        """A random split for a time series reports an error the model never faces.

        Validation rows would share days — and therefore every history feature — with
        training rows, so early stopping would pick its round count against data the
        model had effectively already seen.
        """
        dataset = synthetic_dataset()

        models = train(dataset, seed=42, validation_tail=0.2)

        issues = sorted(set(dataset.issued_at))
        cut = issues[max(1, int(len(issues) * 0.8))]
        expected_valid = sum(1 for issued in dataset.issued_at if issued >= cut)
        assert models.metadata.validation_rows == expected_valid
        assert models.metadata.rows == len(dataset) - expected_valid

    def test_the_split_is_by_issue_time_not_by_row(self):
        """Two targets from one issue share every history feature.

        Splitting by row would put them on opposite sides of the boundary, and the
        validation set would contain rows the model had effectively already trained on.
        """
        dataset = synthetic_dataset()

        models = train(dataset, seed=42, validation_tail=0.2)

        # Every issue lands wholly on one side, so both counts are multiples of the
        # per-issue row count.
        assert models.metadata.validation_rows % TARGETS_PER_ISSUE == 0
        assert models.metadata.rows % TARGETS_PER_ISSUE == 0

    def test_an_empty_dataset_is_refused(self):
        with pytest.raises(ValueError, match="empty dataset"):
            train(Dataset(region="UK"), seed=42)

    def test_a_dataset_with_one_issue_time_cannot_be_split(self):
        dataset = synthetic_dataset()
        single = Dataset(
            region="UK",
            rows=dataset.rows[:TARGETS_PER_ISSUE],
            labels=dataset.labels[:TARGETS_PER_ISSUE],
            issued_at=dataset.issued_at[:TARGETS_PER_ISSUE],
            target_ts=dataset.target_ts[:TARGETS_PER_ISSUE],
        )

        with pytest.raises(ValueError, match="two distinct issue times"):
            train(single, seed=42)

    def test_a_feature_order_mismatch_is_refused(self):
        # The artifact is bound to the column order; training on a different one would
        # produce a model whose columns mean something else at inference.
        dataset = synthetic_dataset()
        dataset.feature_names = ("wrong", "order")

        with pytest.raises(ValueError, match="feature order"):
            train(dataset, seed=42)


class TestQuantiles:
    def test_all_three_quantiles_are_trained(self):
        models = train(synthetic_dataset(), seed=42)

        assert set(models.boosters) == set(QUANTILES)

    def test_the_quantiles_are_ordered_on_average(self):
        """q10 <= q50 <= q90, at least in aggregate.

        Independent quantile models can cross on individual rows — a known property,
        not a bug — but a systematic inversion would mean the interval is meaningless,
        and the Safety Guard derives its margin from that interval (ARCHITECTURE §7).
        """
        dataset = synthetic_dataset(noise=4.0)
        models = train(dataset, seed=42)

        predictions = models.quantile_predictions(dataset.rows[:200])
        mean_q10 = sum(predictions[0.1]) / len(predictions[0.1])
        mean_q50 = sum(predictions[0.5]) / len(predictions[0.5])
        mean_q90 = sum(predictions[0.9]) / len(predictions[0.9])

        assert mean_q10 < mean_q50 < mean_q90

    def test_the_model_learns_the_signal_rather_than_a_constant(self):
        """Otherwise every test above would pass on a model that predicts the mean."""
        dataset = synthetic_dataset()
        models = train(dataset, seed=42)

        predicted = models.quantile_predictions(dataset.rows[:400])[0.5]

        assert max(predicted) - min(predicted) > 5.0


class TestVersioning:
    def test_versions_sort_chronologically_and_name_their_seed(self):
        # Sortable so `latest` is unambiguous; self-describing so a directory listing
        # answers "which seed?" without opening a file.
        early = version_for(datetime(2026, 8, 5, 9, 30, tzinfo=UTC), 42)
        late = version_for(datetime(2026, 8, 5, 16, 45, tzinfo=UTC), 42)

        assert early < late
        assert early == "20260805T0930-seed42"
        assert "seed42" in late

    def test_the_layout_separates_region_and_variant(self, tmp_path):
        directory = save(train(synthetic_dataset(), seed=42, variant=VARIANT_FULL), tmp_path, "v9")

        assert directory == tmp_path / "UK" / VARIANT_FULL / "v9"

    def test_loading_a_directory_without_metadata_fails_clearly(self, tmp_path):
        (tmp_path / "empty").mkdir()

        with pytest.raises(FileNotFoundError, match=r"metadata\.json"):
            load(tmp_path / "empty")
