from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell"))
from region_pairs import correspond  # noqa: E402

LEFT = [0.05, 0.25, 0.30, 0.55]
RIGHT = [0.62, 0.25, 0.90, 0.55]
REF = [(0.9, LEFT), (0.7, RIGHT)]


def test_shared_best_match_does_not_hide_lost_eye():
    row = correspond(REF, [(0.94, LEFT), (0.91, LEFT)], 0.4)
    assert len(row["pairs"]) == 1
    assert row["min_matched_iou"] == 1
    assert row["worst_reference_iou"] == 0 and row["missing"] == [1]
    assert len(row["additional"]) == 1


def test_score_order_does_not_change_identity():
    row = correspond(REF, [(0.8, RIGHT), (0.5, LEFT)], 0.4)
    assert [(p["ref"], p["cand"]) for p in row["pairs"]] == [(0, 1), (1, 0)]
    assert row["pairs"][0]["margin_cand"] == pytest.approx(0.1)
    assert row["worst_reference_iou"] == 1


def test_below_threshold_is_an_omission():
    row = correspond(REF, [(0.399, RIGHT), (0.4, LEFT)], 0.4)
    assert row["missing"] == [1] and not row["additional"]
    assert row["pairs"][0]["margin_cand"] == 0


def test_no_reference_is_distinct_from_missed_detections():
    assert correspond([], [], 0.4)["worst_reference_iou"] is None
    assert correspond([], REF, 0.4)["additional"] == [0, 1]
    assert correspond(REF, [], 0.4)["missing"] == [0, 1]
