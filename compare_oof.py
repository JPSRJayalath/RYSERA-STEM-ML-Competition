#!/usr/bin/env python3
"""
Paired before/after comparison of two OOF tables written by bike_rental_v2026_11.py (predictions/oof_<RUN_TAG>.csv).
 
    python compare_oof.py predictions/oof_before.csv predictions/oof_after.csv [--col pred_cf] [--boot 4000]
 
Rules that keep the comparison honest:
  * both files must come from the SAME fold protocol (same OUTER_SPLITS / OUTER_REPEATS / FOLD_SEED / PIN_STORMS_TO_TRAIN),
    so each model is scored on exactly the same validation rows (rows are paired on (repeat, date));
  * RMSE is computed on all paired rows, on integer-rounded predictions (= the submission format);
  * uncertainty is a bootstrap over DAYS (a day appears once per repeat, so resampling rows would overstate the sample size).
 
Default column is pred_cf (blend weights cross-fitted over days). pred_in uses weights fitted on the rows it is scored on.
"""
import argparse
 
import numpy as np
import pandas as pd
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--col", default="pred_cf", choices=["pred_cf", "pred_in"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
 
    old = pd.read_csv(a.old, parse_dates=["date"])
    new = pd.read_csv(a.new, parse_dates=["date"])
    for name, df in (("old", old), ("new", new)):
        if df.duplicated(["repeat", "date"]).any():
            raise SystemExit(f"{name}: duplicate (repeat, date) rows - not a valid OOF table")
    m = old.merge(new, on=["repeat", "date"], suffixes=("_old", "_new"))
    if len(m) != len(old) or len(m) != len(new):
        print(f"[WARN] row sets differ (old={len(old)}, new={len(new)}, paired={len(m)}): the runs used different folds or "
              f"different pinned days. Only the paired rows are compared; re-run both with identical protocol flags.")
    if len(m) == 0:
        raise SystemExit("no paired rows")
    if not np.allclose(m["y_old"], m["y_new"]):
        raise SystemExit("y differs for the same (repeat, date): the files do not describe the same data")
 
    y = m["y_old"].to_numpy(float)
    c_old, c_new = f"{a.col}_old", f"{a.col}_new"
    p_old = np.rint(np.clip(m[c_old].to_numpy(float), 0, None))
    p_new = np.rint(np.clip(m[c_new].to_numpy(float), 0, None))
    m["se_old"] = (y - p_old) ** 2
    m["se_new"] = (y - p_new) ** 2
 
    rm_old, rm_new = float(np.sqrt(m["se_old"].mean())), float(np.sqrt(m["se_new"].mean()))
    raw_old = float(np.sqrt(np.mean((y - np.clip(m[c_old], 0, None)) ** 2)))
    raw_new = float(np.sqrt(np.mean((y - np.clip(m[c_new], 0, None)) ** 2)))
 
    per_day = m.groupby("date")[["se_old", "se_new"]].mean()
    d = per_day.to_numpy()
    n_days = len(d)
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, n_days, size=(a.boot, n_days))
    diff = np.sqrt(d[idx, 1].mean(axis=1)) - np.sqrt(d[idx, 0].mean(axis=1))
    lo, hi = np.percentile(diff, [2.5, 97.5])
 
    per_rep = m.groupby("repeat")[["se_old", "se_new"]].mean().pipe(lambda t: np.sqrt(t["se_new"]) - np.sqrt(t["se_old"]))
 
    print(f"paired rows: {len(m)}   distinct days: {n_days}   repeats: {m['repeat'].nunique()}   column: {a.col}")
    print(f"RMSE old (rounded ints): {rm_old:.2f}    new: {rm_new:.2f}    (unrounded: {raw_old:.2f} / {raw_new:.2f})")
    print(f"delta (new - old): {rm_new - rm_old:+.2f}   95% bootstrap CI over days: [{lo:+.2f}, {hi:+.2f}]   "
          f"P(new better) = {(diff < 0).mean():.3f}")
    print("delta per repeat: " + ", ".join(f"{v:+.2f}" for v in per_rep.to_numpy()))
    moved = (per_day["se_new"] - per_day["se_old"]).sort_values()
    print("days that improved most (change in squared error):", ", ".join(f"{k.date()} ({v:+.0f})" for k, v in moved.head(3).items()))
    print("days that worsened most (change in squared error):", ", ".join(f"{k.date()} ({v:+.0f})" for k, v in moved.tail(3).items()))
    ok = hi < 0 and bool((per_rep < 0).all())
    print("VERDICT:", "improvement supported (CI below 0 and better in every repeat)" if ok else
          "NOT supported at 95% (keep the simpler/older variant unless there is another reason)")
 
 
if __name__ == "__main__":
    main()
 