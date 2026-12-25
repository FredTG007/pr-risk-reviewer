from __future__ import annotations

import random

import pytest

from pr_risk_reviewer.hillclimber import (
    compile_suite,
    evaluate,
    hillclimb,
    l2_distance,
    stratified_folds,
    stratified_split,
)
from pr_risk_reviewer.models import SIGNALS
from pr_risk_reviewer.rules import RuleSet, param_bounds

FEATS = [s for s in SIGNALS if s != "criticality"]


def synthetic_suite(n_pos=24, n_neg=36, seed=3):
    """Bugs live in *hotspot* files; clean commits are big but cold.

    The baseline over-weights size & criticality, so it is fooled; a tuned rule
    set that trusts the hotspot signal should separate the classes.
    """
    rng = random.Random(seed)
    cases = []
    for i in range(n_pos + n_neg):
        label = 1 if i < n_pos else 0
        hunks = []
        for j in range(rng.randint(2, 5)):
            sig = {s: round(rng.uniform(0, 0.3), 3) for s in FEATS}
            if label:
                sig["hotspot"] = round(rng.uniform(0.7, 1.0), 3)
                sig["size"] = round(rng.uniform(0.0, 0.3), 3)
                dom = "ui_frontend"
            else:
                sig["hotspot"] = round(rng.uniform(0.0, 0.25), 3)
                sig["size"] = round(rng.uniform(0.7, 1.0), 3)
                sig["complexity"] = round(rng.uniform(0.5, 0.9), 3)
                dom = "api_contracts"
            hunks.append({"id": f"{i}:{j}", "file": f"f{j}.py", "domain": dom, "mechanical": 0.0, "signals": sig,
                          "added": 10, "removed": 2, "bug_hunk": bool(label) if j == 0 else (None if label else False)})
        cases.append({"id": f"c{i}", "label": label, "kind": "bug_inducing" if label else "clean", "hunks": hunks})
    return {"cases": cases, "repos": [{"name": "synthetic"}]}


def test_evaluate_metric_math():
    suite = {"cases": [
        {"id": "p1", "label": 1, "hunks": [{"domain": "auth_security", "mechanical": 0, "signals": {s: 1.0 for s in FEATS}, "added": 5, "removed": 0, "bug_hunk": True}]},
        {"id": "p2", "label": 1, "hunks": [{"domain": "tests_docs", "mechanical": 0, "signals": {s: 0.0 for s in FEATS}, "added": 5, "removed": 0, "bug_hunk": True}]},
        {"id": "n1", "label": 0, "hunks": [{"domain": "tests_docs", "mechanical": 0, "signals": {s: 0.0 for s in FEATS}, "added": 5, "removed": 0, "bug_hunk": False}]},
        {"id": "n2", "label": 0, "hunks": [{"domain": "auth_security", "mechanical": 0, "signals": {s: 1.0 for s in FEATS}, "added": 5, "removed": 0, "bug_hunk": False}]},
    ]}
    m = evaluate(RuleSet(), compile_suite(suite), with_predictions=True)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5 and m["fpr"] == 0.5
    assert m["hunk_precision"] == 0.5 and m["hunk_recall"] == 0.5
    assert 0 < m["soft_f1"] < 1
    assert [p["flagged"] for p in m["predictions"]] == [True, False, False, True]


def test_stratified_split_and_folds():
    cases = compile_suite(synthetic_suite())
    tr, va = stratified_split(cases, 0.25, seed=1)
    assert len(tr) + len(va) == len(cases) and not {c.id for c in tr} & {c.id for c in va}
    assert sum(c.label for c in va) == 6
    folds = stratified_folds(cases, 4, seed=1)
    assert len(folds) == 4 and sum(len(f) for f in folds) == len(cases)
    assert all(sum(c.label for c in f) == 6 for f in folds)


def test_hillclimb_improves_f1_and_generalises():
    suite = synthetic_suite()
    tuned, rep = hillclimb(suite, iterations=25, restarts=3, seed=5, folds=3, reg=0.02)
    b, t = rep["baseline"], rep["tuned"]
    assert t["train"]["f1"] > b["train"]["f1"]
    assert t["val"]["f1"] >= b["val"]["f1"] and t["val"]["f1"] >= 0.8
    assert rep["cv"]["tuned"]["f1"] > rep["cv"]["baseline"]["f1"]
    assert rep["lift"]["val_f1"] >= 0
    # The search learned to trust the hotspot signal over size.
    assert tuned.signal_weights["hotspot"] > RuleSet().signal_weights["hotspot"]
    # Trajectory: baseline first, best-so-far objective never decreases.
    traj = rep["trajectory"]
    assert traj[0]["iteration"] == 0 and len(traj) == 1 + 25 * 3
    objs = [p["objective"] for p in traj]
    assert all(b2 >= a2 - 1e-9 for a2, b2 in zip(objs, objs[1:]))
    assert rep["weight_deltas"][0]["param"] in tuned.param_names()
    for n in tuned.param_names():
        lo, hi = param_bounds(n)
        assert lo <= tuned.get(n) <= hi


def test_hillclimb_is_deterministic():
    suite = synthetic_suite()
    a, ra = hillclimb(suite, iterations=8, restarts=2, seed=11, folds=0)
    b, rb = hillclimb(suite, iterations=8, restarts=2, seed=11, folds=0)
    assert a.to_dict() == b.to_dict()
    assert ra["tuned"]["all"] == rb["tuned"]["all"] and ra["cv"] is None


def test_regularisation_keeps_rules_near_baseline():
    suite = synthetic_suite()
    loose, _ = hillclimb(suite, iterations=15, restarts=2, seed=2, folds=0, reg=0.0)
    tight, _ = hillclimb(suite, iterations=15, restarts=2, seed=2, folds=0, reg=5.0)
    assert l2_distance(tight, RuleSet()) < l2_distance(loose, RuleSet())


def test_hillclimb_rejects_degenerate_suites():
    with pytest.raises(ValueError):
        hillclimb({"cases": []})
    only_pos = synthetic_suite(n_pos=5, n_neg=0)
    with pytest.raises(ValueError):
        hillclimb(only_pos)
