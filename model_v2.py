import json
import os
import warnings

warnings.filterwarnings("ignore")

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline, make_pipeline

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

PATH = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition/datasets"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v2.json")
SEEDS = (42, 2024, 777)

# Extreme shutdown days (e.g., Hurricane Sandy on 2012-10-29 with 22 rentals)
# Excluded from neighbor averages so adjacent test days (2012-10-27, 2012-11-01)
# are not pulled down by 1,500+ rentals. Still scored honestly in CV validation.
STORM_DATES = {pd.Timestamp("2012-10-29"), pd.Timestamp("2012-10-30")}


# ------------------------------------------------------------------ 0. JSON State Helpers
def load_saved_state(path=STATE_FILE):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"[INFO] Loaded tuning history from {path} ({len(data.get('models', {}))} models)")
            return data
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Could not read {path} ({e}). Starting fresh.")
    return {"models": {}, "ensemble": {}}


def save_state(state, path=STATE_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ------------------------------------------------------------------ 1. Load & Clean
train = pd.read_csv(f"{PATH}/train.csv").drop_duplicates().copy()
test = pd.read_csv(f"{PATH}/test.csv").copy()
# Fixes the 6 corrupted 10x rental rows in train.csv
train["rentals"] = train["casual"] + train["registered"]

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)
full["date"] = pd.to_datetime(full["date"])
for c in ("temp_c", "wind_speed", "feels_like_c"):
    full[c] = full[c].replace(-999, np.nan)
full["humidity_pct"] = full["humidity_pct"].replace(0, np.nan)
full["weather"] = (
    full["weather"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace({"cleer": "clear"})
)
full = full.sort_values("date").reset_index(drop=True)

# Impute missing temp_c via linear fit on feels_like_c (RMSE ~1.11C vs ~1.92C for time interpolation)
valid_temp = full["temp_c"].notna() & full["feels_like_c"].notna()
slope, intercept = np.polyfit(full.loc[valid_temp, "feels_like_c"], full.loc[valid_temp, "temp_c"], 1)
missing_temp = full["temp_c"].isna() & full["feels_like_c"].notna()
full.loc[missing_temp, "temp_c"] = slope * full.loc[missing_temp, "feels_like_c"] + intercept

for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = full[c].interpolate(limit_direction="both")


# ------------------------------------------------------------------ 2. Feature Engineering
full["t"] = (full["date"] - pd.Timestamp("2011-01-01")).dt.days
full["year"] = full["date"].dt.year - 2011
full["month"] = full["date"].dt.month
full["dow"] = full["date"].dt.day_of_week
full["doy"] = full["date"].dt.day_of_year
full["wcode"] = full["weather"].map({"clear": 0, "mist_cloudy": 1, "light_rain_snow": 2}).fillna(1)
full["is_bad_weather"] = (full["wcode"] == 2).astype(float)

full["doy_sin"] = np.sin(2 * np.pi * full["doy"] / 365.25)
full["doy_cos"] = np.cos(2 * np.pi * full["doy"] / 365.25)
full["doy_sin2"] = np.sin(4 * np.pi * full["doy"] / 365.25)
full["doy_cos2"] = np.cos(4 * np.pi * full["doy"] / 365.25)
full["dow_sin"] = np.sin(2 * np.pi * full["dow"] / 7)
full["dow_cos"] = np.cos(2 * np.pi * full["dow"] / 7)

# Calendar effects around Christmas/New Year and adjacent holidays
full["is_xmas_week"] = (
    ((full["month"] == 12) & (full["date"].dt.day >= 24))
    | ((full["month"] == 1) & (full["date"].dt.day <= 2))
).astype(float)
full["is_holiday_adj"] = (
    (full["is_holiday"].shift(1).fillna(0) == 1)
    | (full["is_holiday"].shift(-1).fillna(0) == 1)
).astype(float)

full["temp_diff"] = full["feels_like_c"] - full["temp_c"]
full["temp_sq"] = full["temp_c"] ** 2
full["temp_hum"] = full["temp_c"] * full["humidity_pct"]
full["ideal_temp"] = np.exp(-0.5 * ((full["temp_c"] - 24.0) / 8.0) ** 2)
full["discomfort"] = full["humidity_pct"] * full["wind_speed"] / 100.0

for c in ("temp_c", "wcode", "humidity_pct", "wind_speed"):
    full[f"{c}_prev"] = full[c].shift(1).bfill()
    full[f"{c}_next"] = full[c].shift(-1).ffill()
    full[f"{c}_roll3"] = full[c].rolling(3, center=True, min_periods=1).mean()
full["temp_change"] = full["temp_c"] - full["temp_c_prev"]

BASE = [
    "t", "year", "month", "dow", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2",
    "dow_sin", "dow_cos", "is_holiday", "is_workingday", "is_xmas_week",
    "is_holiday_adj", "wcode", "is_bad_weather", "temp_c", "feels_like_c",
    "humidity_pct", "wind_speed", "temp_change", "temp_diff", "temp_sq",
    "temp_hum", "ideal_temp", "discomfort",
] + [
    f"{c}_{s}"
    for c in ("temp_c", "wcode", "humidity_pct", "wind_speed")
    for s in ("prev", "next", "roll3")
]

SMOOTH_BASE = [
    "t", "doy_sin", "doy_cos", "dow_sin", "dow_cos",
    "is_holiday", "is_workingday", "is_xmas_week", "is_holiday_adj",
    "wcode", "is_bad_weather", "temp_c", "humidity_pct", "wind_speed", "ideal_temp",
]


def add_leak_free_weather_neighbors(tr, te, inner_splits=5):
    """
    Leak-free weather-normalized temporal neighbors:
    1. Computes base_tr via inner OOF CV (never in-sample predictions) so tr and te
       share the exact same out-of-sample error distribution.
    2. Uses nanmedian and masks Hurricane Sandy dates from the neighbor pool so
       adjacent test days are not corrupted by extreme shutdown outliers.
    """
    tr_out = tr.copy().reset_index(drop=True)
    te_out = te.copy().reset_index(drop=True)

    inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=42)
    base_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ("casual", "registered")}
    base_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ("casual", "registered")}

    for tgt in ("casual", "registered"):
        for itr, iva in inner_kf.split(tr_out):
            bm = HistGradientBoostingRegressor(
                loss="poisson",
                max_iter=300,
                learning_rate=0.03,
                max_leaf_nodes=12,
                min_samples_leaf=12,
                l2_regularization=3.0,
                random_state=42,
            ).fit(tr_out.iloc[itr][BASE], tr_out.iloc[itr][tgt])
            base_tr[tgt][iva] = bm.predict(tr_out.iloc[iva][BASE])
            base_te[tgt] += bm.predict(te_out[BASE]) / inner_splits

    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()

    def _compute(df, df_base, exclude_self):
        feats = {}
        d = np.abs(df["t"].to_numpy()[:, None] - tr_out["t"].to_numpy()[None, :]).astype(float)
        if exclude_self:
            d[d == 0] = np.inf
        # Exclude extreme storm shutdown days from being used as neighbors
        d[:, is_storm] = np.inf

        same_wd = df["is_workingday"].to_numpy()[:, None] == tr_out["is_workingday"].to_numpy()[None, :]
        d_same = np.where(same_wd, d, np.inf)

        for tag, dist in (("all", d), ("wd", d_same)):
            order = np.argsort(dist, axis=1)
            for tgt in ("casual", "registered"):
                yr = tr_out[tgt].to_numpy(float)
                res_r = yr - base_tr[tgt]
                for k in (5, 10):
                    idx = order[:, :k]
                    valid = np.isfinite(np.take_along_axis(dist, idx, axis=1))
                    vals = np.where(valid, yr[idx], np.nan)
                    res_vals = np.where(valid, res_r[idx], np.nan)
                    feats[f"nb_{tgt}_{tag}_{k}"] = np.nanmedian(vals, axis=1)
                    feats[f"wnb_{tgt}_{tag}_{k}"] = df_base[tgt] + np.nanmedian(res_vals, axis=1)
        return pd.DataFrame(feats, index=df.index)

    tr_nb = _compute(tr_out, base_tr, exclude_self=True)
    te_nb = _compute(te_out, base_te, exclude_self=False)
    return pd.concat([tr_out, tr_nb], axis=1), pd.concat([te_out, te_nb], axis=1), list(tr_nb.columns)


# ------------------------------------------------------------------ 3. Precompute CV Folds
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)

folds = []
for tr_idx, va_idx in rkf.split(lab):
    tr_f, va_f, nb_cols = add_leak_free_weather_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx])
    feats = BASE + nb_cols
    wnb_cols = [c for c in nb_cols if c.startswith("wnb_")]
    smooth_feats = SMOOTH_BASE + wnb_cols
    folds.append((tr_f, va_f, feats, smooth_feats))

print(f"Precomputed {len(folds)} leak-free CV folds.\n")


def sample_weights(df):
    """Downweight Hurricane Sandy shutdown days during training so RMSE loss doesn't distort normal weather."""
    w = np.ones(len(df), dtype=float)
    w[df["date"].isin(STORM_DATES).to_numpy()] = 0.15
    return w


def fit_with_weights(model, X, y, w):
    """Pass sample_weight directly to estimators, or to the final step of a sklearn Pipeline."""
    if isinstance(model, Pipeline):
        last_step = model.steps[-1][0]
        try:
            return model.fit(X, y, **{f"{last_step}__sample_weight": w})
        except (TypeError, ValueError):
            return model.fit(X, y)
    try:
        return model.fit(X, y, sample_weight=w)
    except (TypeError, ValueError):
        return model.fit(X, y)


def eval_cv(build_fn, target="split", use_smooth=False, return_oof=False):
    rmses, oof_list = [], []
    for tr_f, va_f, feats, smooth_feats in folds:
        cols = smooth_feats if use_smooth else feats
        w = sample_weights(tr_f)
        if target == "split":
            pred = np.zeros(len(va_f), dtype=float)
            for sub_tgt in ("casual", "registered"):
                m = fit_with_weights(build_fn(sub_tgt, 42), tr_f[cols], tr_f[sub_tgt], w)
                pred += np.clip(m.predict(va_f[cols]), 0, None)
        else:
            m = fit_with_weights(build_fn("rentals", 42), tr_f[cols], tr_f["rentals"], w)
            pred = np.clip(m.predict(va_f[cols]), 0, None)
        rmses.append(root_mean_squared_error(va_f["rentals"], pred))
        oof_list.append(pred)
    if return_oof:
        return float(np.mean(rmses)), np.concatenate(oof_list)
    return float(np.mean(rmses))


# ------------------------------------------------------------------ 4. Core Diverse Model Builders
def build_cat(params, sub_tgt, seed=42):
    loss = "Poisson" if sub_tgt == "casual" else "RMSE"
    p = {**params, "loss_function": loss, "random_seed": seed, "verbose": 0}
    return CatBoostRegressor(**p)


def build_lgb(params, sub_tgt, seed=42):
    obj = "poisson" if sub_tgt == "casual" else "regression"
    p = {**params, "objective": obj, "subsample_freq": 1, "random_state": seed, "verbose": -1}
    return LGBMRegressor(**p)


def build_xgb(params, sub_tgt, seed=42):
    obj = "reg:tweedie" if sub_tgt == "casual" else "reg:squarederror"
    p = {**params, "objective": obj, "random_state": seed, "n_jobs": -1}
    if obj != "reg:tweedie":
        p.pop("tweedie_variance_power", None)
    return XGBRegressor(**p)


def build_hgb(params, sub_tgt, seed=42):
    loss = "poisson" if sub_tgt == "casual" else "squared_error"
    p = {**params, "loss": loss, "random_state": seed}
    return HistGradientBoostingRegressor(**p)


def build_et(params, sub_tgt, seed=42):
    return ExtraTreesRegressor(**params, random_state=seed, n_jobs=-1)


def build_spline(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=params["degree"], include_bias=False),
        Ridge(alpha=params["alpha"]),
    )


def build_krr(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
    )


def build_svr(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
    )


def build_gp(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=2.0, nu=1.5)
            + RBF(length_scale=1.5)
            + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=seed,
        ),
    )


def build_bayes_ridge(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), BayesianRidge())


# ------------------------------------------------------------------ 5. Optuna Objectives (Compact, Regularized)
def tune_cat(trial, target):
    params = {
        "iterations": trial.suggest_int("iterations", 400, 1400, step=200),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 25.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "random_strength": trial.suggest_float("random_strength", 0.5, 4.0),
    }
    return eval_cv(lambda sub_tgt, s: build_cat(params, sub_tgt, s), target=target)


def tune_lgb(trial, target):
    max_depth = trial.suggest_int("max_depth", 3, 6)
    max_leaves = min(24, 2 ** max_depth)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": max_depth,
        "num_leaves": trial.suggest_int("num_leaves", 4, max_leaves),
        "min_child_samples": trial.suggest_int("min_child_samples", 8, 25),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
    }
    return eval_cv(lambda sub_tgt, s: build_lgb(params, sub_tgt, s), target=target)


def tune_xgb(trial, target):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
    }
    if target == "split":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.5)
    return eval_cv(lambda sub_tgt, s: build_xgb(params, sub_tgt, s), target=target)


def tune_hgb(trial, target):
    params = {
        "max_iter": trial.suggest_int("max_iter", 200, 800, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 6, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 8, 25),
        "l2_regularization": trial.suggest_float("l2_regularization", 0.5, 20.0, log=True),
    }
    return eval_cv(lambda sub_tgt, s: build_hgb(params, sub_tgt, s), target=target)


def tune_et(trial, target):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 700, step=100),
        "max_depth": trial.suggest_int("max_depth", 8, 18),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
        "max_features": trial.suggest_float("max_features", 0.5, 0.95),
    }
    return eval_cv(lambda sub_tgt, s: build_et(params, sub_tgt, s), target=target)


def tune_spline(trial, target):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 5.0, 3000.0, log=True),
    }
    return eval_cv(lambda sub_tgt, s: build_spline(params, sub_tgt, s), target=target, use_smooth=True)


def tune_krr(trial, target):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.08, log=True),
    }
    return eval_cv(lambda sub_tgt, s: build_krr(params, sub_tgt, s), target=target, use_smooth=True)


def tune_svr(trial, target):
    params = {
        "C": trial.suggest_float("C", 50.0, 4000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 2.0, 120.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_cv(lambda sub_tgt, s: build_svr(params, sub_tgt, s), target=target, use_smooth=True)


# ------------------------------------------------------------------ 6. Tune Focused Ensemble (11 Models)
# Fewer, stronger, genuinely diverse models reduce OOF selection bias on 585 rows.
TUNERS = [
    ("CAT_split",    tune_cat,    build_cat,    "split",   False, 25),
    ("CAT_direct",   tune_cat,    build_cat,    "rentals", False, 20),
    ("LGB_split",    tune_lgb,    build_lgb,    "split",   False, 25),
    ("XGB_split",    tune_xgb,    build_xgb,    "split",   False, 25),
    ("HGB_split",    tune_hgb,    build_hgb,    "split",   False, 20),
    ("ET_split",     tune_et,     build_et,     "split",   False, 20),
    ("SPLINE_split", tune_spline, build_spline, "split",   True,  20),
    ("KRR_split",    tune_krr,    build_krr,    "split",   True,  25),
    ("SVR_split",    tune_svr,    build_svr,    "split",   True,  25),
]

state = load_saved_state(STATE_FILE)
best_configs = {}
oof_preds = {}

for name, tune_fn, build_fn, tgt, use_smooth, n_trials in TUNERS:
    prev_entry = state["models"].get(name)
    prev_params = prev_entry.get("best_params") if prev_entry else None
    prev_rmse = prev_entry.get("best_cv_rmse", float("inf")) if prev_entry else float("inf")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    if prev_params:
        study.enqueue_trial(prev_params)

    study.optimize(
        lambda trial: tune_fn(trial, tgt),
        n_trials=n_trials,
        show_progress_bar=False,
        catch=(ValueError, FloatingPointError, np.linalg.LinAlgError),
    )

    if not any(t.value is not None for t in study.trials):
        print(f"[WARN] {name} produced no valid trials. Skipping.")
        continue

    chosen_params = study.best_params if study.best_value <= prev_rmse else prev_params
    cv_mean, oof_vec = eval_cv(
        lambda sub_tgt, s: build_fn(chosen_params, sub_tgt, s),
        target=tgt,
        use_smooth=use_smooth,
        return_oof=True,
    )

    best_configs[name] = (build_fn, chosen_params, tgt, use_smooth)
    oof_preds[name] = oof_vec
    state["models"][name] = {
        "best_cv_rmse": round(cv_mean, 5),
        "best_params": chosen_params,
    }
    save_state(state, STATE_FILE)
    print(f"{name:13s} | CV RMSE: {cv_mean:.2f}")

for name, build_fn, tgt in [
    ("GP_split",    build_gp,          "split"),
    ("BAYES_split", build_bayes_ridge, "split"),
]:
    best_configs[name] = (build_fn, {}, tgt, True)
    cv_m, oof_v = eval_cv(lambda sub_tgt, s: build_fn({}, sub_tgt, s), target=tgt, use_smooth=True, return_oof=True)
    oof_preds[name] = oof_v
    state["models"][name] = {"best_cv_rmse": round(cv_m, 5), "best_params": {}}
    save_state(state, STATE_FILE)
    print(f"{name:13s} | CV RMSE: {cv_m:.2f} (Auto-Tuned)")


# ------------------------------------------------------------------ 7. Regularized Blend Weights
def optimize_blend_weights(oof_dict, y_true, l2_penalty=15.0):
    names = list(oof_dict.keys())
    P = np.column_stack([oof_dict[n] for n in names])

    def loss(w):
        w = w / np.sum(w)
        return root_mean_squared_error(y_true, P @ w) + l2_penalty * np.sum(w ** 2)

    w0 = np.ones(len(names)) / len(names)
    res = minimize(loss, w0, method="SLSQP", bounds=[(0, 1)] * len(names))
    w_opt = res.x / np.sum(res.x)
    return dict(zip(names, w_opt))


y_oof = np.concatenate([va_f["rentals"].to_numpy() for _, va_f, _, _ in folds])
weights = optimize_blend_weights(oof_preds, y_oof)
opt_oof_pred = sum(weights[n] * oof_preds[n] for n in weights)
overall_oof = root_mean_squared_error(y_oof, opt_oof_pred)
overall_oof_int = root_mean_squared_error(y_oof, np.rint(np.clip(opt_oof_pred, 0, None)))

print("\nOptimal Ensemble Weights:")
for n, w in sorted(weights.items(), key=lambda x: -x[1]):
    if w > 0.005:
        print(f"  {n:13s}: {w:.3f}")

print(f"\nLeak-Free OOF RMSE (float): {overall_oof:.2f}")
print(f"Leak-Free OOF RMSE (int)  : {overall_oof_int:.2f}")

state["ensemble"] = {
    "overall_oof_rmse": round(overall_oof, 5),
    "overall_oof_rmse_int": round(overall_oof_int, 5),
    "weights": {n: round(w, 5) for n, w in weights.items() if w > 0.001},
}
save_state(state, STATE_FILE)


# ------------------------------------------------------------------ 8. Multi-Seed Final Fit & Integer Submission
tr_full, te_full, nb_cols = add_leak_free_weather_neighbors(lab, unl)
feats_full = BASE + nb_cols
smooth_feats_full = SMOOTH_BASE + [c for c in nb_cols if c.startswith("wnb_")]
w_full = sample_weights(tr_full)

final_blend = np.zeros(len(te_full), dtype=float)
for name, (build_fn, params, tgt, use_smooth) in best_configs.items():
    w = weights[name]
    if w <= 1e-4:
        continue
    cols = smooth_feats_full if use_smooth else feats_full
    seed_pred = np.zeros(len(te_full), dtype=float)
    for seed in SEEDS:
        if tgt == "split":
            pred = np.zeros(len(te_full), dtype=float)
            for sub_tgt in ("casual", "registered"):
                m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_full[cols], tr_full[sub_tgt], w_full)
                pred += np.clip(m.predict(te_full[cols]), 0, None)
        else:
            m = fit_with_weights(build_fn(params, "rentals", seed), tr_full[cols], tr_full["rentals"], w_full)
            pred = np.clip(m.predict(te_full[cols]), 0, None)
        seed_pred += pred / len(SEEDS)
    final_blend += w * seed_pred

# Round to nearest non-negative integer so predictions are whole counts (e.g., 2548 not 2548.2243)
unl["rentals"] = np.rint(np.clip(final_blend, 0, None)).astype(int)
submission = test[["row_id"]].merge(unl[["row_id", "rentals"]], on="row_id", how="left")
assert submission["rentals"].notna().all() and len(submission) == len(test)
submission["rentals"] = submission["rentals"].astype(int)

oof_tag = int(round(overall_oof_int))
out_path = f"{PATH}/submission_oof_{oof_tag}.csv"
submission.to_csv(out_path, index=False)
print(f"Saved integer submission to: {out_path}")
print(submission.head())