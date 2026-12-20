import numpy as np
import pytest

from retina3d.evaluate import at_threshold, best_f1, lesion_metrics


def test_best_f1_picks_the_score_where_f1_peaks():
    rows = np.array([[0.9, 1], [0.8, 1], [0.7, 0], [0.6, 1], [0.5, 0], [0.4, 0]], float)  # (score, is_tp)
    r = best_f1(rows, n_gt=4)
    # after 2: p 1, r .5, f1 .667; after 4: p .75, r .75, f1 .75 -> threshold 0.6
    assert r["conf_f1"] == 0.6 and r["f1"] == pytest.approx(0.75)
    a = at_threshold(rows, 4, 0.8)
    assert a["p_at"] == 1.0 and a["r_at"] == 0.5 and a["f1_at"] == pytest.approx(2 / 3)
    none = at_threshold(rows, 4, 0.95)  # nothing shown: precision undefined, recall 0
    assert np.isnan(none["p_at"]) and none["r_at"] == 0.0


def test_lesion_metrics_reports_thresholds_per_class():
    gt = (np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float), np.array([0, 1]))
    pred = (np.array([[1, 1, 9, 9], [70, 70, 80, 80], [51, 51, 59, 59]], float), np.array([0.9, 0.8, 0.3]),
            np.array([0, 0, 1]))  # fmt: skip
    m = lesion_metrics([pred], [gt], ["a", "b"], conf={"a": 0.85, "b": 0.5}).set_index("name")
    assert m.loc["a", "conf_f1"] == 0.9 and m.loc["a", "f1"] == 1.0  # the false positive at 0.8 is cut
    assert m.loc["a", "f1_at"] == 1.0 and m.loc["b", "r_at"] == 0.0  # b's only hit scores below 0.5
    assert "conf_f1" in m.columns and np.isnan(m.loc["mean"].get("conf_f1", np.nan))
