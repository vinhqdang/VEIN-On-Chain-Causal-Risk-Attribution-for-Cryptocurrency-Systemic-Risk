"""Unit tests for the helpers of the revision R1 analyses (multiplicity, benchmark, episodes)."""
import numpy as np
import pandas as pd

import run_benchmark as rbm
import run_multiplicity as rmu
from vein import episode_fit as ef
from vein import pipeline as pl


def test_holm_step_down_is_monotone_and_adjusts_by_rank():
    adj = rmu.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03)
    assert np.isclose(adj["c"], 0.06)
    assert np.isclose(adj["b"], 0.06)          # monotone: never below the previous step
    assert all(0.0 <= v <= 1.0 for v in adj.values())


def test_bh_rejects_the_step_up_set_at_level_q():
    res = rmu.bh({"a": 0.001, "b": 0.01, "c": 0.2, "d": 0.5}, q=0.10)
    assert [k for k, v in res.items() if v["reject"]] == ["a", "b"]
    assert not res["c"]["reject"] and not res["d"]["reject"]


def test_two_sided_p_bounds():
    rng = np.random.default_rng(0)
    centred = rng.normal(size=4000)
    assert rmu.two_sided_p(centred) > 0.8
    assert rmu.two_sided_p(np.full(100, 0.5)) == 0.0     # every draw positive
    assert rmu.two_sided_p(np.full(100, -0.5)) == 0.0
    assert rmu.two_sided_p(np.array([np.nan, 1.0, -1.0])) <= 1.0


def test_restrict_graph_keeps_only_kept_entities():
    g = {"nodes": ["a", "b", "c"],
         "edges": [{"from": "a", "to": "b"}, {"from": "c", "to": "b"}, {"from": "b", "to": "c"}],
         "parents": {"a": [], "b": ["a", "c"], "c": ["b"]}}
    r = ef.restrict_graph(g, ["a", "b"])
    assert r["nodes"] == ["a", "b"]
    assert r["edges"] == [{"from": "a", "to": "b"}]
    assert r["parents"] == {"a": [], "b": ["a"]}


def test_granger_graph_finds_the_driver_and_not_the_reverse():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 1] + 0.1 * rng.normal()
    stress = pd.DataFrame({"x": x, "y": y})
    g = rbm.granger_graph(stress, ["x", "y"])
    assert "x" in g["parents"]["y"]
    assert "y" not in g["parents"]["x"]
    assert {(e["from"], e["to"]) for e in g["edges"]} == {("x", "y")}


def test_episode_table_is_ordered_and_the_default_is_the_oct_event():
    assert pl.EPISODES["oct2025"]["event"] == (pl.EVENT_START, pl.EVENT_END)
    for name, cfg in pl.EPISODES.items():
        s, e = cfg["event"]
        assert s <= e, name
        assert pd.Timestamp(cfg["win"][0]) <= s and e <= pd.Timestamp(cfg["win"][1]) + pd.Timedelta("1D"), name
    assert pl.EPISODES["oct2025"]["lido"] and not pl.EPISODES["ftx"]["lido"]
