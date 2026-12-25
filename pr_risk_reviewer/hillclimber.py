"""Hill-climb RuleSet weights against a mined regression eval suite.

Evaluation semantics
--------------------
* **Case level (primary).** A case (historical commit) is *flagged* when its
  aggregated PR score reaches ``pr_gate``. Positives are fix / revert /
  bug-inducing commits; negatives are clean controls. We report Precision,
  Recall (= case catch rate), F1, FPR and accuracy.
* **Hunk level (secondary).** Known bug hunks (SZZ-blamed lines, fix sites) versus
  hunks from clean commits; a hunk is flagged when it is ``MUST_REVIEW``. This
  penalises rule sets that flag *everything* inside a commit.

Optimisation
------------
Multi-restart coordinate ascent with simulated-annealing acceptance and
step-size annealing, on a stratified train split. The objective is
``0.7·F1_case + 0.3·F1_hunk − λ·‖θ − θ_baseline‖²`` (L2 pull towards the
hand-written baseline to avoid trivial overfitting). The held-out validation split
is *only observed*, never optimised, and a stratified k-fold cross-validation
re-runs the whole search per fold for an honest generalisation estimate.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable

from . import __version__
from .models import DOMAINS, SIGNALS
from .rules import RuleSet, param_bounds, param_step

_FEATURE_SIGNALS = [s for s in SIGNALS if s != "criticality"]

#: Temperature (in score points) of the sigmoid used by the soft-F1 surrogate objective.
SOFT_TAU = 6.0


@dataclass(slots=True)
class CHunk:
    sig: tuple[float, ...]
    dom: int
    mech: float
    lines: int
    bug: bool | None


@dataclass(slots=True)
class CCase:
    id: str
    label: int
    hunks: list[CHunk]


def compile_suite(suite: dict[str, Any]) -> list[CCase]:
    out: list[CCase] = []
    dom_index = {d: i for i, d in enumerate(DOMAINS)}
    for c in suite["cases"]:
        hs = [
            CHunk(
                tuple(float(h["signals"].get(s, 0.0)) for s in _FEATURE_SIGNALS),
                dom_index.get(h["domain"], dom_index["api_contracts"]),
                float(h.get("mechanical", 0.0)),
                int(h.get("added", 0)) + int(h.get("removed", 0)),
                h.get("bug_hunk"),
            )
            for h in c["hunks"]
        ]
        out.append(CCase(c["id"], int(c["label"]), hs))
    return out


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def evaluate(rules: RuleSet, cases: list[CCase], *, with_predictions: bool = False) -> dict[str, Any]:
    """Score every case under ``rules`` and compute case- and hunk-level metrics."""
    total_w = sum(max(0.0, rules.signal_weights[s]) for s in SIGNALS) or 1.0
    w_crit = max(0.0, rules.signal_weights["criticality"]) * 100.0 / total_w
    ws = [max(0.0, rules.signal_weights[s]) * 100.0 / total_w for s in _FEATURE_SIGNALS]
    dws = [rules.domain_weights[d] for d in DOMAINS]
    damp_k = rules.mechanical_damping
    must = rules.must_review
    spot = rules.spot_check
    tp = fp = fn = tn = 0
    htp = hfp = hfn = htn = 0
    caught = bug_total = 0
    must_lines = all_lines = 0
    load_sum = 0.0
    s_tp = s_fp = s_fn = 0.0   # soft (sigmoid-margin) confusion counts, case level
    sh_tp = sh_fp = sh_fn = 0.0  # soft confusion counts, hunk level
    tau = SOFT_TAU
    preds: list[dict[str, Any]] = []
    for case in cases:
        scored: list[tuple[float, int]] = []
        for h in case.hunks:
            raw = w_crit * dws[h.dom]
            sig = h.sig
            for i in range(len(ws)):
                raw += ws[i] * sig[i]
            if h.mech >= 0.5:
                raw *= 1.0 - damp_k * h.mech
            s = 100.0 if raw > 100.0 else raw
            scored.append((s, h.lines))
            flagged = s >= must
            all_lines += h.lines
            if flagged:
                must_lines += h.lines
            if h.bug is not None:
                z = (s - must) / tau
                ph = 1.0 / (1.0 + math.exp(-z)) if z > -30 else 0.0
                if h.bug:
                    sh_tp += ph
                    sh_fn += 1.0 - ph
                else:
                    sh_fp += ph
            if h.bug is True:
                bug_total += 1
                if s >= spot:
                    caught += 1
                if flagged:
                    htp += 1
                else:
                    hfn += 1
            elif h.bug is False:
                if flagged:
                    hfp += 1
                else:
                    htn += 1
        case_lines = sum(n for _, n in scored) or 1
        load_sum += sum(n for sc, n in scored if sc >= must) / case_lines
        pr = rules.aggregate(scored)
        pred = pr >= rules.pr_gate
        z = (pr - rules.pr_gate) / tau
        pc = 1.0 / (1.0 + math.exp(-z)) if z > -30 else 0.0
        if case.label:
            s_tp += pc
            s_fn += 1.0 - pc
        else:
            s_fp += pc
        if case.label and pred:
            tp += 1
        elif case.label:
            fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
        if with_predictions:
            preds.append({"id": case.id, "label": case.label, "score": pr, "flagged": pred})
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    hp = _safe_div(htp, htp + hfp)
    hr = _safe_div(htp, htp + hfn)
    hf1 = _safe_div(2 * hp * hr, hp + hr)
    res: dict[str, Any] = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(_safe_div(fp, fp + tn), 4),
        "accuracy": round(_safe_div(tp + tn, tp + tn + fp + fn), 4),
        "catch_rate": round(_safe_div(caught, bug_total), 4),
        "hunk_precision": round(hp, 4),
        "hunk_recall": round(hr, 4),
        "hunk_f1": round(hf1, 4),
        "review_load": round(_safe_div(load_sum, len(cases)), 4),          # mean per-PR MUST_REVIEW line share
        "pooled_review_load": round(_safe_div(must_lines, all_lines), 4),
        "soft_f1": round(_safe_div(2 * s_tp, 2 * s_tp + s_fp + s_fn), 4),
        "soft_hunk_f1": round(_safe_div(2 * sh_tp, 2 * sh_tp + sh_fp + sh_fn), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "cases": len(cases),
    }
    if with_predictions:
        res["predictions"] = preds
    return res


def l2_distance(a: RuleSet, b: RuleSet) -> float:
    """Squared distance between two rule sets, each parameter normalised by its range."""
    d = 0.0
    for n in a.param_names():
        lo, hi = param_bounds(n)
        d += ((a.get(n) - b.get(n)) / (hi - lo)) ** 2
    return d


def objective(m: dict[str, Any], rules: RuleSet, base: RuleSet, reg: float, load_penalty: float = 0.1) -> float:
    """Hard F1 for what we report, plus soft-F1 surrogates so the search can cross plateaus."""
    case = 0.6 * m["f1"] + 0.4 * m["soft_f1"]
    hunk = 0.5 * m["hunk_f1"] + 0.5 * m["soft_hunk_f1"]
    return 0.7 * case + 0.3 * hunk - reg * l2_distance(rules, base) - load_penalty * m["review_load"]


def stratified_split(cases: list[CCase], val_frac: float, seed: int) -> tuple[list[CCase], list[CCase]]:
    rng = random.Random(seed)
    train: list[CCase] = []
    val: list[CCase] = []
    for label in (1, 0):
        group = [c for c in cases if c.label == label]
        rng.shuffle(group)
        k = int(round(len(group) * val_frac))
        if len(group) >= 2:
            k = min(max(1, k), len(group) - 1)
        else:
            k = 0
        val.extend(group[:k])
        train.extend(group[k:])
    return train, val


def stratified_folds(cases: list[CCase], k: int, seed: int) -> list[list[CCase]]:
    rng = random.Random(seed)
    folds: list[list[CCase]] = [[] for _ in range(k)]
    for label in (1, 0):
        group = [c for c in cases if c.label == label]
        rng.shuffle(group)
        for i, c in enumerate(group):
            folds[i % k].append(c)
    return [f for f in folds if f]


def _perturb(rules: RuleSet, rng: random.Random, scale: float) -> RuleSet:
    r = rules.copy()
    for n in r.param_names():
        r.set(n, r.get(n) + rng.gauss(0.0, 1.0) * param_step(n) * scale)
    return r


def optimize(
    train: list[CCase],
    base: RuleSet,
    *,
    iterations: int = 40,
    restarts: int = 4,
    seed: int = 7,
    reg: float = 0.05,
    temperature: float = 0.03,
    load_penalty: float = 0.1,
    on_iteration: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[RuleSet, float]:
    """Multi-restart coordinate ascent + simulated annealing. Returns ``(best_rules, best_objective)``."""
    rng = random.Random(seed)
    names = base.param_names()
    best_rules = base.copy("tuned")
    best_obj = objective(evaluate(best_rules, train), best_rules, base, reg, load_penalty)
    for restart in range(max(1, restarts)):
        cur = base.copy("tuned") if restart == 0 else _perturb(base, rng, 1.5)
        cur_obj = objective(evaluate(cur, train), cur, base, reg, load_penalty)
        steps = {n: param_step(n) for n in names}
        for it in range(1, iterations + 1):
            temp = temperature * (1.0 - (it - 1) / iterations) ** 2
            accepted = 0
            improved = False
            order = names[:]
            rng.shuffle(order)
            for n in order:
                dirs = [1.0, -1.0]
                rng.shuffle(dirs)
                for sgn in dirs:
                    cand = cur.copy()
                    cand.set(n, cur.get(n) + sgn * steps[n] * rng.uniform(0.5, 1.5))
                    if cand.get(n) == cur.get(n):
                        continue
                    obj = objective(evaluate(cand, train), cand, base, reg, load_penalty)
                    delta = obj - cur_obj
                    if delta > 1e-9 or (temp > 0 and delta < 0 and rng.random() < math.exp(delta / temp)):
                        cur, cur_obj = cand, obj
                        accepted += 1
                        if obj > best_obj + 1e-9:
                            best_rules, best_obj = cand.copy("tuned"), obj
                            improved = True
                        break
            if not improved:
                for n in steps:
                    steps[n] *= 0.8
            if on_iteration:
                on_iteration({"restart": restart, "iteration": it, "temperature": round(temp, 5), "accepted": accepted,
                              "current_objective": round(cur_obj, 4), "best": best_rules, "best_objective": round(best_obj, 4)})
    best_rules.name = "tuned"
    return best_rules, best_obj


def weight_deltas(base: RuleSet, tuned: RuleSet) -> list[dict[str, Any]]:
    rows = []
    for n in base.param_names():
        lo, hi = param_bounds(n)
        b, t = base.get(n), tuned.get(n)
        rows.append({"param": n, "baseline": round(b, 4), "tuned": round(t, 4), "delta": round(t - b, 4),
                     "relative": round((t - b) / (hi - lo), 4)})
    rows.sort(key=lambda r: -abs(r["relative"]))
    return rows


def hillclimb(
    suite: dict[str, Any],
    base: RuleSet | None = None,
    *,
    iterations: int = 60,
    restarts: int = 6,
    seed: int = 7,
    val_frac: float = 0.3,
    folds: int = 4,
    reg: float = 0.1,
    load_penalty: float = 0.2,
    progress: Callable[[str], None] | None = None,
) -> tuple[RuleSet, dict[str, Any]]:
    """Run the full hill-climb. Returns ``(tuned_rules, report_dict)``."""
    started = time.time()
    base = (base or RuleSet()).copy("baseline")
    cases = compile_suite(suite)
    if not cases:
        raise ValueError("eval suite has no cases")
    if not any(c.label for c in cases) or all(c.label for c in cases):
        raise ValueError("eval suite needs both positive and negative cases")
    train, val = stratified_split(cases, val_frac, seed)
    if not val:
        val = train

    trajectory: list[dict[str, Any]] = []
    base_train, base_val = evaluate(base, train), evaluate(base, val)
    trajectory.append({"step": 0, "restart": 0, "iteration": 0, "train": _slim(base_train), "val": _slim(base_val),
                       "objective": round(objective(base_train, base, base, reg, load_penalty), 4), "current_objective": None,
                       "temperature": None, "accepted": 0})
    last_best: list[Any] = [None, None]

    def record(ev: dict[str, Any]) -> None:
        rules = ev["best"]
        if last_best[0] is not rules:
            last_best[0] = rules
            last_best[1] = (evaluate(rules, train), evaluate(rules, val))
        tr, va = last_best[1]
        trajectory.append({"step": len(trajectory), "restart": ev["restart"], "iteration": ev["iteration"],
                           "train": _slim(tr), "val": _slim(va), "objective": ev["best_objective"],
                           "current_objective": ev["current_objective"], "temperature": ev["temperature"], "accepted": ev["accepted"]})
        if progress and ev["iteration"] % 10 == 0:
            progress(f"  restart {ev['restart']} iter {ev['iteration']:>3}: best objective {ev['best_objective']:.4f} "
                     f"(train F1 {tr['f1']:.3f}, val F1 {va['f1']:.3f})")

    tuned, best_obj = optimize(train, base, iterations=iterations, restarts=restarts, seed=seed, reg=reg,
                              load_penalty=load_penalty, on_iteration=record)

    # ---- k-fold cross-validation of the whole search procedure -------------------
    cv_block: dict[str, Any] | None = None
    if folds and folds >= 2 and len(cases) >= folds * 2:
        fold_sets = stratified_folds(cases, folds, seed + 1)
        per_fold = []
        tuned_preds: list[dict[str, Any]] = []
        base_preds: list[dict[str, Any]] = []
        for i, held in enumerate(fold_sets):
            tr = [c for j, f in enumerate(fold_sets) if j != i for c in f]
            if not any(c.label for c in tr) or all(c.label for c in tr):
                continue
            fr, _ = optimize(tr, base, iterations=max(10, iterations // 2), restarts=max(1, restarts // 2), seed=seed + 11 * (i + 1), reg=reg,
                             load_penalty=load_penalty)
            mt = evaluate(fr, held, with_predictions=True)
            mb = evaluate(base, held, with_predictions=True)
            tuned_preds += mt["predictions"]
            base_preds += mb["predictions"]
            per_fold.append({"fold": i + 1, "held_out": len(held), "positives": sum(c.label for c in held),
                             "baseline_f1": mb["f1"], "tuned_f1": mt["f1"]})
            if progress:
                progress(f"  CV fold {i + 1}/{len(fold_sets)}: held-out F1 baseline {mb['f1']:.3f} -> tuned {mt['f1']:.3f}")
        cv_block = {"folds": len(per_fold), "per_fold": per_fold, "baseline": _pooled(base_preds), "tuned": _pooled(tuned_preds)}

    all_base, all_tuned = evaluate(base, cases), evaluate(tuned, cases)
    tuned_train, tuned_val = evaluate(tuned, train), evaluate(tuned, val)
    report = {
        "schema_version": 1,
        "tool": {"name": "pr-risk-reviewer", "version": __version__},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": {"cases": len(cases), "positives": sum(c.label for c in cases), "negatives": sum(1 - c.label for c in cases),
                  "hunks": sum(len(c.hunks) for c in cases), "repos": [r.get("name") for r in suite.get("repos", [])]},
        "config": {"iterations": iterations, "restarts": restarts, "seed": seed, "val_frac": val_frac, "folds": folds, "reg": reg, "load_penalty": load_penalty,
                   "objective": "0.7*(0.6*F1_case + 0.4*softF1_case) + 0.3*(0.5*F1_hunk + 0.5*softF1_hunk) - reg*L2(theta - theta_baseline) - load_penalty*review_load",
                   "algorithm": "multi-restart coordinate ascent + simulated annealing, step-size annealing"},
        "split": {"train": len(train), "val": len(val), "train_positives": sum(c.label for c in train), "val_positives": sum(c.label for c in val)},
        "baseline": {"train": base_train, "val": base_val, "all": all_base},
        "tuned": {"train": tuned_train, "val": tuned_val, "all": all_tuned, "objective": round(best_obj, 4)},
        "lift": {
            "train_f1": round(tuned_train["f1"] - base_train["f1"], 4),
            "val_f1": round(tuned_val["f1"] - base_val["f1"], 4),
            "all_f1": round(all_tuned["f1"] - all_base["f1"], 4),
            "cv_f1": round(cv_block["tuned"]["f1"] - cv_block["baseline"]["f1"], 4) if cv_block else None,
            "hunk_f1": round(all_tuned["hunk_f1"] - all_base["hunk_f1"], 4),
        },
        "cv": cv_block,
        "trajectory": trajectory,
        "weight_deltas": weight_deltas(base, tuned),
        "baseline_rules": base.to_dict(),
        "tuned_rules": tuned.to_dict(),
        "predictions": {"baseline": evaluate(base, cases, with_predictions=True)["predictions"],
                        "tuned": evaluate(tuned, cases, with_predictions=True)["predictions"]},
        "elapsed_sec": round(time.time() - started, 2),
    }
    return tuned, report


def _slim(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("precision", "recall", "f1", "fpr", "hunk_f1", "catch_rate", "review_load")
    return {k: m[k] for k in keys}


def _pooled(preds: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for p in preds if p["label"] and p["flagged"])
    fp = sum(1 for p in preds if not p["label"] and p["flagged"])
    fn = sum(1 for p in preds if p["label"] and not p["flagged"])
    tn = sum(1 for p in preds if not p["label"] and not p["flagged"])
    pr = _safe_div(tp, tp + fp)
    rc = _safe_div(tp, tp + fn)
    return {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(_safe_div(2 * pr * rc, pr + rc), 4),
            "fpr": round(_safe_div(fp, fp + tn), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
