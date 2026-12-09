#!/usr/bin/env python3
"""
Offline blend lab: compare ways of combining the per-model OOF predictions exported by bike_rental_v2026_11.py
(predictions/oof_models_<RUN_TAG>.csv) WITHOUT re-fitting a single model - seconds instead of hours.
 
    python blend_lab.py predictions/oof_models_X.csv                      # strategy table
    python blend_lab.py predictions/oof_models_X.csv --lomo               # + drop-one-model analysis
    python blend_lab.py predictions/oof_models_X.csv --export-weights w.json --strategy-id 4
         then:  BLEND_WEIGHTS_FILE=w.json EVAL_ONLY=1 python bike_rental_v2026_11.py      (final recipe uses those weights)
 
How strategies are scored (same as the PRIMARY number of the training script):
  * days are split into groups; the blend weights and alpha used for a group are fitted on the OTHER groups' rows only;
  * RMSE is on all rows, integer-rounded predictions (= submission format);
  * the table averages over several random day-groupings, rows are paired across strategies, and the 95% interval comes
    from a bootstrap over DAYS (a day appears once per repeat, so resampling rows would overstate the sample size).
Check: "strategy 0, grouping seed 0" must equal the PRIMARY line the training script printed for the same run.
 
Limits: this removes blend-weight optimism. It does NOT remove the optimism of hyper-parameter tuning on the same folds, and the
pool of models is fixed. Adopt a strategy only if it beats strategy 0 with the interval below 0 - and prefer the simpler one on a tie.
"""
import argparse
import json
 
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
 
TARGETS = ("casual", "registered", "rentals")
DEFAULT_EXCLUDE = "2011-08-27,2012-10-29,2012-10-30"   # storm days: never used to FIT blend weights (as in the training script)
 
 
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
 
 
# ---------------------------------------------------------------- weight rules: (P[n, m], y[n]) -> w[m]
def w_slsqp(l2):
    def f(P, y):
        m = P.shape[1]
 
        def loss(w):
            w = np.clip(w, 0.0, None)
            s = w.sum()
            if s <= 1e-12:
                return 1e9
            w = w / s
            return rmse(y, P @ w) + l2 * np.sum(w ** 2)
 
        res = minimize(loss, np.ones(m) / m, method="SLSQP", bounds=[(0.0, 1.0)] * m,
                       constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
        w = np.clip(res.x, 0.0, None)
        return w / w.sum()
    return f
 
 
def w_equal(P, y):
    return np.ones(P.shape[1]) / P.shape[1]
 
 
def w_topn(n):
    def f(P, y):
        err = np.sqrt(((P - y[:, None]) ** 2).mean(axis=0))
        k = min(n, P.shape[1])
        w = np.zeros(P.shape[1])
        w[np.argsort(err)[:k]] = 1.0 / k
        return w
    return f
 
 
def w_caruana(iters):
    """Greedy forward selection with replacement (Caruana et al.): robust on small samples."""
    def f(P, y):
        counts = np.zeros(P.shape[1])
        cur = np.zeros(len(y))
        for k in range(1, iters + 1):
            cand = (cur[:, None] * (k - 1) + P) / k
            j = int(np.argmin(((cand - y[:, None]) ** 2).mean(axis=0)))
            counts[j] += 1
            cur = cand[:, j]
        return counts / counts.sum()
    return f
 
 
def build_strategies():
    def S(name, w, alpha="fit", cal_model=False, cal_total=False):
        return {"name": name, "w": w, "alpha": alpha, "cal_model": cal_model, "cal_total": cal_total}
    return [
        S("slsqp l2=22  (what the training script does)", w_slsqp(22.0)),
        S("slsqp l2=6", w_slsqp(6.0)),
        S("slsqp l2=80", w_slsqp(80.0)),
        S("equal weights, all models", w_equal),
        S("equal weights, best 6 per target", w_topn(6)),
        S("equal weights, best 4 per target", w_topn(4)),
        S("caruana greedy selection (25 steps)", w_caruana(25)),
        S("slsqp l2=22, alpha=1  (casual+registered only)", w_slsqp(22.0), alpha=1.0),
        S("slsqp l2=22, alpha=0  (direct rentals only)", w_slsqp(22.0), alpha=0.0),
        S("slsqp l2=22, alpha=0.5 fixed", w_slsqp(22.0), alpha=0.5),
        S("slsqp l2=22 + calibrate the total (a+b*p)", w_slsqp(22.0), cal_total=True),
        S("slsqp l2=22 + per-model linear calibration", w_slsqp(22.0), cal_model=True),
        S("equal weights, best 6 + calibrate the total", w_topn(6), cal_total=True),
    ]
 
 
# ---------------------------------------------------------------- data
def load(path, exclude):
    df = pd.read_csv(path, parse_dates=["date"])
    names, P, y = {}, {}, {}
    for t in TARGETS:
        cols = [c for c in df.columns if c.endswith("_" + t) and not c.startswith("y_")]
        if not cols:
            raise SystemExit(f"no model columns found for target '{t}' in {path}")
        names[t] = [c[: -(len(t) + 1)] for c in cols]
        P[t] = df[cols].to_numpy(float)
        y[t] = df[f"y_{t}"].to_numpy(float)
    dates = df["date"].to_numpy()
    days = np.unique(dates)
    day_idx = np.searchsorted(days, dates)
    excl = pd.to_datetime([d for d in exclude.split(",") if d])
    keep = ~pd.Series(dates).isin(excl).to_numpy()
    return {"P": P, "y": y, "names": names}, days, day_idx, keep
 
 
def make_groups(n_days, day_idx, n_groups, n_seeds):
    # identical to the training script's crossfit_blend: permutation of the sorted unique days, modulo n_groups
    return [(np.random.default_rng(s).permutation(n_days) % n_groups)[day_idx] for s in range(n_seeds)]
 
 
# ---------------------------------------------------------------- cross-fitted blending
def fit_blend(strategy, data, fit_mask):
    """Fit weights (and calibrations) on fit_mask rows. Returns a function rows_mask -> total prediction for those rows."""
    cal, w_by_t = {}, {}
    Pfit = {}
    for t in TARGETS:
        P, y = data["P"][t], data["y"][t]
        Pf = P[fit_mask]
        if strategy["cal_model"]:
            cal[t] = [np.polyfit(Pf[:, j], y[fit_mask], 1) for j in range(P.shape[1])]
            Pf = np.column_stack([cal[t][j][0] * Pf[:, j] + cal[t][j][1] for j in range(P.shape[1])])
        w_by_t[t] = strategy["w"](Pf, y[fit_mask])
        Pfit[t] = Pf
 
    def blend_rows(mask):
        out = {}
        for t in TARGETS:
            Pm = data["P"][t][mask]
            if strategy["cal_model"]:
                Pm = np.column_stack([cal[t][j][0] * Pm[:, j] + cal[t][j][1] for j in range(Pm.shape[1])])
            out[t] = Pm @ w_by_t[t]
        return out
 
    bf = {t: Pfit[t] @ w_by_t[t] for t in TARGETS}
    yf = data["y"]["rentals"][fit_mask]
    split_f = bf["casual"] + bf["registered"]
    a = strategy["alpha"]
    if a == "fit":
        a = float(minimize_scalar(lambda a_: rmse(yf, a_ * split_f + (1.0 - a_) * bf["rentals"]),
                                  bounds=(0.40, 1.0), method="bounded").x)
    tot_f = a * split_f + (1.0 - a) * bf["rentals"]
    slope, icpt = (np.polyfit(tot_f, yf, 1) if strategy["cal_total"] else (1.0, 0.0))
 
    def predict(mask):
        b = blend_rows(mask)
        return slope * (a * (b["casual"] + b["registered"]) + (1.0 - a) * b["rentals"]) + icpt
 
    return predict, w_by_t, a
 
 
def cross_fit(strategy, data, grp, n_groups, keep):
    out = np.full(len(grp), np.nan)
    for g in range(n_groups):
        predict, _, _ = fit_blend(strategy, data, (grp != g) & keep)
        hold = grp == g
        out[hold] = predict(hold)
    return out
 
 
def score(strategy, data, groups, n_groups, keep):
    """Per-row squared error of the integer-rounded cross-fitted prediction, averaged over the grouping seeds."""
    y = data["y"]["rentals"]
    se = np.zeros(len(y))
    first = None
    for s, grp in enumerate(groups):
        r = np.rint(np.clip(cross_fit(strategy, data, grp, n_groups, keep), 0, None))
        se += (y - r) ** 2 / len(groups)
        if s == 0:
            first = rmse(y, r)
    return se, first
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof_models")
    ap.add_argument("--seeds", type=int, default=5, help="random day-groupings to average over")
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE)
    ap.add_argument("--lomo", action="store_true", help="also report the effect of dropping each model (baseline rule)")
    ap.add_argument("--export-weights", default="")
    ap.add_argument("--strategy-id", type=int, default=0)
    a = ap.parse_args()
 
    data, days, day_idx, keep = load(a.oof_models, a.exclude)
    n_rows, n_days = len(day_idx), len(days)
    groups = make_groups(n_days, day_idx, a.groups, a.seeds)
    print(f"rows={n_rows}  distinct days={n_days}  repeats={n_rows / n_days:.1f}  rows excluded from weight fitting={int((~keep).sum())}")
    print("models per target: " + ", ".join(f"{t}={len(data['names'][t])}" for t in TARGETS))
 
    strategies = build_strategies()
    res = []
    for sid, st in enumerate(strategies):
        se, first = score(st, data, groups, a.groups, keep)
        res.append((se, first))
        print(f"  [{sid:2d}] done", flush=True)
    base_se, base_first = res[0]
    print(f"\ncheck: strategy 0, grouping seed 0 -> {base_first:.2f}   (must equal the PRIMARY line of the training script for this run)\n")
 
    day_cnt = np.bincount(day_idx)
    se_day = [np.bincount(day_idx, weights=se) / day_cnt for se, _ in res]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_days, size=(a.boot, n_days))
    boots = [np.sqrt(sd[idx].mean(axis=1)) for sd in se_day]
 
    print(f"{'id':>3}  {'strategy':<50} {'RMSE':>8} {'delta':>8}  {'95% CI over days':>20} {'P(better)':>10}")
    for sid, st in enumerate(strategies):
        r = float(np.sqrt(res[sid][0].mean()))
        if sid == 0:
            print(f"{sid:>3}  {st['name']:<50} {r:8.2f} {'(base)':>8}")
            continue
        d = boots[sid] - boots[0]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{sid:>3}  {st['name']:<50} {r:8.2f} {r - float(np.sqrt(base_se.mean())):+8.2f}  [{lo:+7.2f}, {hi:+7.2f}] {(d < 0).mean():10.3f}")
    print("\nRead: a strategy is only worth adopting if its interval lies below 0; on a tie keep the simpler rule (fewer models, equal weights).")
 
    if a.lomo:
        print("\n--- drop-one-model analysis (baseline rule; negative delta = RMSE gets BETTER without the model) ---")
        base_r = float(np.sqrt(base_se.mean()))
        rows = []
        for t in TARGETS:
            for j, nm in enumerate(data["names"][t]):
                d2 = {"P": dict(data["P"]), "y": data["y"], "names": data["names"]}
                d2["P"][t] = np.delete(data["P"][t], j, axis=1)
                se, _ = score(strategies[0], d2, groups, a.groups, keep)
                rows.append((float(np.sqrt(se.mean())) - base_r, f"{nm}_{t}"))
        for dlt, nm in sorted(rows)[:12]:
            print(f"  drop {nm:<22} delta RMSE {dlt:+.2f}")
        print("  (selection among ~30 noisy deltas is itself optimistic: prune in groups, then re-check the pruned set on a fresh FOLD_SEED run)")
 
    if a.export_weights:
        st = strategies[a.strategy_id]
        if st["cal_model"] or st["cal_total"]:
            raise SystemExit("the training script applies plain weights only; pick a strategy without calibration")
        _, w_by_t, alpha = fit_blend(st, data, keep)
        out = {"strategy": st["name"], "alpha": alpha,
               "weights": {t: {n: float(w) for n, w in zip(data["names"][t], w_by_t[t])} for t in TARGETS}}
        with open(a.export_weights, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nexported weights of strategy [{a.strategy_id}] '{st['name']}' (alpha={alpha:.3f}) to {a.export_weights}")
        for t in TARGETS:
            top = sorted(out["weights"][t].items(), key=lambda kv: -kv[1])[:6]
            print(f"  {t:10s}: " + ", ".join(f"{n} {w:.2f}" for n, w in top if w > 0.005))
 
 
if __name__ == "__main__":
    main()
 