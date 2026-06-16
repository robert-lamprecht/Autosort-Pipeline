"""Tests for Phy label export (cluster_*.tsv keyed by cluster_id 0..N-1)."""
import pytest

pd = pytest.importorskip("pandas")

from sglx_sort import export


def _df(preds, probs):
    return pd.DataFrame({"prediction": preds, "probability": probs})


def test_write_phy_labels_primary(tmp_path):
    df = _df(["sua", "not-sua", "sua"], [0.9, 0.8, 0.7])
    export.write_phy_labels(tmp_path, {"AnoushkaJain3/UnitRefine-mice-sua-classifier": df})

    f = tmp_path / "cluster_classifier_label.tsv"
    lines = f.read_text().strip().splitlines()
    assert lines[0] == "cluster_id\tclassifier_label"
    assert lines[1] == "0\tsua"
    assert lines[2] == "1\tnot-sua"
    assert (tmp_path / "cluster_classifier_probability.tsv").exists()


def test_write_phy_labels_multimodel_adds_per_model_columns(tmp_path):
    export.write_phy_labels(tmp_path, {
        "u/a-model": _df(["sua"], [0.9]),
        "u/b-model": _df(["not-sua"], [0.6]),
    })
    # last model is primary
    assert (tmp_path / "cluster_classifier_label.tsv").read_text().splitlines()[1] == "0\tnot-sua"
    # per-model columns present when >1 model
    assert (tmp_path / "cluster_label_a_model.tsv").exists()
    assert (tmp_path / "cluster_label_b_model.tsv").exists()


def test_write_phy_labels_noop_when_dir_missing(tmp_path):
    missing = tmp_path / "nope"
    export.write_phy_labels(missing, {"u/m": _df(["sua"], [0.9])})
    assert not missing.exists()


def test_write_phy_labels_noop_when_no_results(tmp_path):
    export.write_phy_labels(tmp_path, {})
    assert not (tmp_path / "cluster_classifier_label.tsv").exists()
