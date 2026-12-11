import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "blackwell")))

from pareto import incremental, pareto  # noqa: E402

PARAMS = {"a": 1000, "b": 1000}


def rows():
    return [{"layer": "l1", "role": "a", "e2e_rel_err": 0.01, "gflop_per_pass": 10.0},
            {"layer": "l2", "role": "b", "e2e_rel_err": 0.05, "gflop_per_pass": 10.0},
            {"layer": "l3", "role": "a", "e2e_rel_err": 0.015, "gflop_per_pass": 40.0}]


def test_adds_best_ratio_first():
    c = incremental(rows(), lambda r: 2.0, PARAMS, steps=3)
    assert c[0]["layers"] == ["l3"]
    assert c[-1]["n_layers"] == 3


def test_error_grows_and_savings_grow():
    c = incremental(rows(), lambda r: 2.0, PARAMS, steps=3)
    assert all(b["est_error"] >= a["est_error"] and b["time_saved_gflop"] >= a["time_saved_gflop"] for a, b in zip(c, c[1:]))


def test_pareto_drops_dominated():
    a = {"est_error": 0.1, "time_saved_gflop": 10, "vram_saved_mib": 5}
    b = {"est_error": 0.2, "time_saved_gflop": 5, "vram_saved_mib": 1}
    c = {"est_error": 0.05, "time_saved_gflop": 20, "vram_saved_mib": 8}
    assert pareto([a, b, c]) == [c]


def test_max_error_filters():
    c = incremental(rows(), lambda r: 2.0, PARAMS, steps=3, max_error=0.03)
    assert all(x["est_error"] <= 0.03 for x in c)
