import json
import os
import warnings
warnings.filterwarnings("ignore")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge, BayesianRidge, HuberRegressor, TweedieRegressor, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

PATH = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition/datasets"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v1.json")


# ------------------------------------------------------------------ 0. JSON State Helpers
def load_saved_state(path=STATE_FILE):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"[INFO] Loaded existing tuning history from {path} ({len(data.get('models', {}))} models)")
            return data
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Could not read {path} ({e}). Starting fresh.")
    return {"models": {}, "ensemble": {}}


def save_state(state, path=STATE_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def extract_depth(params):
    for key in ("depth", "max_depth", "max_leaf_nodes"):
        if key in params:
            return params[key]
    return None


# ------------------------------------------------------------------ 1. Load & Clean
train = pd.read_csv(f"{PATH}/train.csv").drop_duplicates().copy()
test = pd.read_csv(f"{PATH}/test.csv").copy()
train["rentals"] = train["casual"] + train["registered"]

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)
full["date"] = pd.to_datetime(full["date"])
for c in ("temp_c", "wind_speed", "feels_like_c"):
    full[c] = full[c].replace(-999, np.nan)
full["humidity_pct"] = full["humidity_pct"].replace(0, np.nan)
full["weather"] = (
    full["weather"].astype("string").str.strip().str.lower()
    .replace({"cleer": "clear"})
)
full = full.sort_values("date").reset_index(drop=True)

for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = full[c].interpolate(limit_direction="both")

# ------------------------------------------------------------------ 2. Features
full["t"] = (full["date"] - pd.Timestamp("2011-01-01")).dt.days
full["year"] = full["date"].dt.year - 2011
full["month"] = full["date"].dt.month
full["dow"] = full["date"].dt.day_of_week
full["doy"] = full["date"].dt.day_of_year
full["wcode"] = full["weather"].map({"clear": 0, "mist_cloudy": 1, "light_rain_snow": 2}).fillna(1)
full["doy_sin"] = np.sin(2 * np.pi * full["doy"] / 365.25)
full["doy_cos"] = np.cos(2 * np.pi * full["doy"] / 365.25)
full["dow_sin"] = np.sin(2 * np.pi * full["dow"] / 7)
full["dow_cos"] = np.cos(2 * np.pi * full["dow"] / 7)

full["temp_diff"] = full["feels_like_c"] - full["temp_c"]
full["temp_sq"] = full["temp_c"] ** 2
full["temp_hum"] = full["temp_c"] * full["humidity_pct"]
full["ideal_temp"] = np.exp(-0.5 * ((full["temp_c"] - 24.0) / 8.0) ** 2)

for c in ("temp_c", "wcode", "humidity_pct", "wind_speed"):
    full[f"{c}_prev"] = full[c].shift(1).bfill()
    full[f"{c}_next"] = full[c].shift(-1).ffill()
    full[f"{c}_roll3"] = full[c].rolling(3, center=True, min_periods=1).mean()
full["temp_change"] = full["temp_c"] - full["temp_c_prev"]

BASE = [
    "t", "year", "month", "dow", "doy_sin", "doy_cos", "dow_sin", "dow_cos",
    "is_holiday", "is_workingday", "wcode", "temp_c", "feels_like_c",
    "humidity_pct", "wind_speed", "temp_change", "temp_diff", "temp_sq",
    "temp_hum", "ideal_temp"
] + [
    f"{c}_{s}" for c in ("temp_c", "wcode", "humidity_pct", "wind_speed")
    for s in ("prev", "next", "roll3")
]

SMOOTH_BASE = [
    "t", "doy_sin", "doy_cos", "dow_sin", "dow_cos",
    "is_holiday", "is_workingday", "wcode", "temp_c",
    "humidity_pct", "wind_speed", "ideal_temp"
]


def add_weather_normalized_neighbors(tr, te):
    tr_out = tr.copy().reset_index(drop=True)
    te_out = te.copy().reset_index(drop=True)

    base_tr, base_te = {}, {}
    for tgt in ("casual", "registered"):
        bm = HistGradientBoostingRegressor(
            loss="poisson", max_iter=350, learning_rate=0.03,
            max_leaf_nodes=12, min_samples_leaf=12, l2_regularization=2.0, random_state=42
        ).fit(tr_out[BASE], tr_out[tgt])
        base_tr[tgt] = bm.predict(tr_out[BASE])
        base_te[tgt] = bm.predict(te_out[BASE])

    def _compute(df, df_base, exclude_self):
        feats = {}
        d = np.abs(df["t"].to_numpy()[:, None] - tr_out["t"].to_numpy()[None, :]).astype(float)
        if exclude_self:
            d[d == 0] = np.inf
        same_wd = df["is_workingday"].to_numpy()[:, None] == tr_out["is_workingday"].to_numpy()[None, :]
        d_same = np.where(same_wd, d, np.inf)

        for tag, dist in (("all", d), ("wd", d_same)):
            order = np.argsort(dist, axis=1)
            for tgt in ("casual", "registered"):
                yr = tr_out[tgt].to_numpy(float)
                res_r = yr - base_tr[tgt]
                for k in (3, 8):
                    idx = order[:, :k]
                    valid = np.isfinite(np.take_along_axis(dist, idx, axis=1))
                    vals = np.where(valid, yr[idx], np.nan)
                    feats[f"nb_{tgt}_{tag}_{k}"] = np.nanmean(vals, axis=1)
                    res_vals = np.where(valid, res_r[idx], np.nan)
                    feats[f"wnb_{tgt}_{tag}_{k}"] = df_base[tgt] + np.nanmean(res_vals, axis=1)
        return pd.DataFrame(feats, index=df.index)

    tr_nb = _compute(tr_out, base_tr, exclude_self=True)
    te_nb = _compute(te_out, base_te, exclude_self=False)
    return pd.concat([tr_out, tr_nb], axis=1), pd.concat([te_out, te_nb], axis=1), list(tr_nb.columns)


# ------------------------------------------------------------------ 3. Precompute CV Folds Once
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)

folds = []
for tr_idx, va_idx in rkf.split(lab):
    tr_f, va_f, nb_cols = add_weather_normalized_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx])
    feats = BASE + nb_cols
    wnb_cols = [c for c in nb_cols if c.startswith("wnb_")]
    smooth_feats = SMOOTH_BASE + wnb_cols
    folds.append((tr_f, va_f, feats, smooth_feats))

print(f"Precomputed {len(folds)} CV folds.\n")


def eval_cv(build_fn, target="rentals", use_smooth=False, return_oof=False):
    rmses, oof_list = [], []
    for tr_f, va_f, feats, smooth_feats in folds:
        cols = smooth_feats if use_smooth else feats
        if target == "split":
            pred = 0.0
            for sub_tgt in ("casual", "registered"):
                m = build_fn(sub_tgt).fit(tr_f[cols], tr_f[sub_tgt])
                pred += np.clip(m.predict(va_f[cols]), 0, None)
        else:
            m = build_fn("rentals").fit(tr_f[cols], tr_f["rentals"])
            pred = np.clip(m.predict(va_f[cols]), 0, None)
        rmses.append(root_mean_squared_error(va_f["rentals"], pred))
        oof_list.append(pred)
    if return_oof:
        return float(np.mean(rmses)), np.concatenate(oof_list)
    return float(np.mean(rmses))


# ------------------------------------------------------------------ 4. Model Builders
def build_cat(params, target):
    p = {**params, "loss_function": "Poisson" if target == "split" else "RMSE", "random_seed": 42, "verbose": 0}
    return CatBoostRegressor(**p)

def build_lgb(params, target):
    p = {**params, "objective": "poisson" if target == "split" else "regression", "subsample_freq": 1, "random_state": 42, "verbose": -1}
    return LGBMRegressor(**p)

def build_xgb(params, target):
    p = {**params, "objective": "reg:tweedie" if target == "split" else "reg:squarederror", "random_state": 42, "n_jobs": -1}
    return XGBRegressor(**p)

def build_gbr(params, target):
    return GradientBoostingRegressor(**params, random_state=42)

def build_hgb(params, target):
    p = {**params, "loss": "poisson" if target == "split" else "squared_error", "random_state": 42}
    return HistGradientBoostingRegressor(**p)

def build_et(params, target):
    return ExtraTreesRegressor(**params, random_state=42, n_jobs=-1)

def build_rf(params, target):
    return RandomForestRegressor(**params, random_state=42, n_jobs=-1)

def build_spline(params, target):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=params["degree"], include_bias=False),
        Ridge(alpha=params["alpha"])
    )

def build_huber_spline(params, target):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=2, include_bias=False),
        HuberRegressor(alpha=params["alpha"], epsilon=params["epsilon"], max_iter=500)
    )

def build_enet_spline(params, target):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=3, include_bias=False),
        StandardScaler(),
        ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=5000, random_state=42)
    )

def build_tweedie_spline(params, target):
    # GLM with log link: predictions are always positive and the variance grows with the mean
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=3, include_bias=False),
        StandardScaler(),
        TweedieRegressor(power=params["power"], alpha=params["alpha"], link="log", max_iter=2000)
    )

def build_knn(params, target):
    return make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=params["n_neighbors"], weights=params["weights"], p=params["p"])
    )

def build_krr(params, target):
    return make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"])
    )

def build_svr(params, target):
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"])
    )

def build_mlp(params, target):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(params["h1"], params["h2"]),
            activation="tanh",
            alpha=params["alpha"],
            learning_rate_init=params["lr"],
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=42
        )
    )

def build_gp(params, target):
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=2.0, nu=1.5) + RBF(length_scale=1.5) + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=42
        )
    )

def build_bayes_ridge(params, target):
    return make_pipeline(StandardScaler(), BayesianRidge())


# ------------------------------------------------------------------ 5. Warm-Start Optuna Objectives
def depth_bounds(saved_params, key, low, high):
    """Narrow search around saved depth (+/-1) when data.json already has a best depth."""
    if saved_params and key in saved_params:
        d = int(saved_params[key])
        return max(low, d - 1), min(high, d + 1)
    return low, high


def tune_cat(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "depth", 2, 7)
    params = {
        "iterations": trial.suggest_int("iterations", 400, 1800, step=200),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "depth": trial.suggest_int("depth", d_low, d_high),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
    }
    return eval_cv(lambda _: build_cat(params, target), target=target)


def tune_lgb(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "max_depth", 2, 7)
    max_depth = trial.suggest_int("max_depth", d_low, d_high)
    max_leaves = min(31, 2 ** max_depth)
    min_leaves = min(4, max_leaves)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": max_depth,
        "num_leaves": trial.suggest_int("num_leaves", min_leaves, max_leaves),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 25),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
    }
    return eval_cv(lambda _: build_lgb(params, target), target=target)


def tune_xgb(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "max_depth", 2, 6)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", d_low, d_high),
        "min_child_weight": trial.suggest_int("min_child_weight", 2, 20),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
    }
    if target == "split":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.05, 1.6)
    return eval_cv(lambda _: build_xgb(params, target), target=target)


def tune_gbr(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "max_depth", 2, 6)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", d_low, d_high),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
    }
    return eval_cv(lambda _: build_gbr(params, target), target=target)


def tune_hgb(trial, target, saved_params=None):
    params = {
        "max_iter": trial.suggest_int("max_iter", 200, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 6, 25),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 25),
        "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 15.0, log=True),
    }
    return eval_cv(lambda _: build_hgb(params, target), target=target)


def tune_et(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "max_depth", 6, 20)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 800, step=100),
        "max_depth": trial.suggest_int("max_depth", d_low, d_high),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
    }
    return eval_cv(lambda _: build_et(params, target), target=target)


def tune_rf(trial, target, saved_params=None):
    d_low, d_high = depth_bounds(saved_params, "max_depth", 6, 20)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 800, step=100),
        "max_depth": trial.suggest_int("max_depth", d_low, d_high),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "max_samples": trial.suggest_float("max_samples", 0.6, 1.0),
    }
    return eval_cv(lambda _: build_rf(params, target), target=target)


def tune_spline(trial, target, saved_params=None):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 10),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 1.0, 5000.0, log=True),
    }
    return eval_cv(lambda _: build_spline(params, target), target=target, use_smooth=True)


def tune_huber(trial, target, saved_params=None):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "alpha": trial.suggest_float("alpha", 0.1, 200.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.1, 2.0),
    }
    return eval_cv(lambda _: build_huber_spline(params, target), target=target, use_smooth=True)


def tune_enet(trial, target, saved_params=None):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "alpha": trial.suggest_float("alpha", 1e-2, 300.0, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 1.0),
    }
    return eval_cv(lambda _: build_enet_spline(params, target), target=target, use_smooth=True)


def tune_tweedie(trial, target, saved_params=None):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "alpha": trial.suggest_float("alpha", 1e-3, 30.0, log=True),
        "power": trial.suggest_float("power", 1.0, 1.9),
    }
    return eval_cv(lambda _: build_tweedie_spline(params, target), target=target, use_smooth=True)


def tune_knn(trial, target, saved_params=None):
    params = {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 30),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_int("p", 1, 2),
    }
    return eval_cv(lambda _: build_knn(params, target), target=target, use_smooth=True)


def tune_krr(trial, target, saved_params=None):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-4, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_cv(lambda _: build_krr(params, target), target=target, use_smooth=True)


def tune_svr(trial, target, saved_params=None):
    params = {
        "C": trial.suggest_float("C", 10.0, 5000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.0, 150.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.2, log=True),
    }
    return eval_cv(lambda _: build_svr(params, target), target=target, use_smooth=True)


def tune_mlp(trial, target, saved_params=None):
    params = {
        "h1": trial.suggest_int("h1", 32, 128, step=32),
        "h2": trial.suggest_int("h2", 16, 64, step=16),
        "alpha": trial.suggest_float("alpha", 1e-2, 20.0, log=True),
        "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
    }
    return eval_cv(lambda _: build_mlp(params, target), target=target, use_smooth=True)


# ------------------------------------------------------------------ 6. Run Studies with data.json Warm-Start + Save
# (name, tuner, builder, target mode, use smooth feature set, n_trials)
TUNERS = [
    ("CAT_direct",   tune_cat,    build_cat,          "rentals", False, 35),
    ("CAT_split",    tune_cat,    build_cat,          "split",   False, 35),
    ("LGB_direct",   tune_lgb,    build_lgb,          "rentals", False, 40),
    ("LGB_split",    tune_lgb,    build_lgb,          "split",   False, 40),
    ("XGB_direct",   tune_xgb,    build_xgb,          "rentals", False, 40),
    ("XGB_split",    tune_xgb,    build_xgb,          "split",   False, 40),
    ("GBR_direct",   tune_gbr,    build_gbr,          "rentals", False, 30),
    ("GBR_split",    tune_gbr,    build_gbr,          "split",   False, 20),
    ("HGB_direct",   tune_hgb,    build_hgb,          "rentals", False, 30),
    ("HGB_split",    tune_hgb,    build_hgb,          "split",   False, 30),
    ("ET_direct",    tune_et,     build_et,           "rentals", False, 25),
    ("ET_split",     tune_et,     build_et,           "split",   False, 20),
    ("RF_direct",    tune_rf,     build_rf,           "rentals", False, 25),
    ("RF_split",     tune_rf,     build_rf,           "split",   False, 20),
    ("SPLINE_dir",   tune_spline, build_spline,       "rentals", True,  25),
    ("HUBER_dir",    tune_huber,  build_huber_spline, "rentals", True,  25),
    ("ENET_direct",  tune_enet,   build_enet_spline,  "rentals", True,  25),
    ("TWEEDIE_dir",  tune_tweedie, build_tweedie_spline, "rentals", True, 25),
    ("TWEEDIE_split", tune_tweedie, build_tweedie_spline, "split", True, 25),
    ("KNN_direct",   tune_knn,    build_knn,          "rentals", True,  30),
    ("KRR_direct",   tune_krr,    build_krr,          "rentals", True,  35),
    ("KRR_split",    tune_krr,    build_krr,          "split",   True,  35),
    ("SVR_direct",   tune_svr,    build_svr,          "rentals", True,  35),
    ("SVR_split",    tune_svr,    build_svr,          "split",   True,  35),
    ("MLP_direct",   tune_mlp,    build_mlp,          "rentals", True,  25),
]

state = load_saved_state(STATE_FILE)
best_configs = {}
oof_preds = {}

for name, tune_fn, build_fn, tgt, use_smooth, n_trials in TUNERS:
    prev_entry = state["models"].get(name)
    prev_params = prev_entry.get("best_params") if prev_entry else None
    prev_rmse = prev_entry.get("best_cv_rmse", float("inf")) if prev_entry else float("inf")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))

    # Warm-start from data.json if previous best parameters exist
    if prev_params:
        study.enqueue_trial(prev_params)

    try:
        study.optimize(
            lambda trial: tune_fn(trial, tgt, saved_params=prev_params),
            n_trials=n_trials,
            show_progress_bar=False,
            catch=(ValueError, FloatingPointError, np.linalg.LinAlgError),
        )
    except Exception as e:
        print(f"[WARN] {name} tuning failed ({e}). Skipping this model.")
        continue

    if len(study.trials) == 0 or not any(t.value is not None for t in study.trials):
        print(f"[WARN] {name} produced no valid trials. Skipping.")
        continue

    # Keep whichever parameter set achieved lower CV RMSE (new search vs saved state)
    if study.best_value <= prev_rmse:
        chosen_params = study.best_params
        status = "UPDATED" if prev_entry else "NEW"
    else:
        chosen_params = prev_params
        status = "KEPT_SAVED"

    cv_mean, oof_vec = eval_cv(
        lambda _: build_fn(chosen_params, tgt),
        target=tgt,
        use_smooth=use_smooth,
        return_oof=True,
    )

    best_configs[name] = (build_fn, chosen_params, tgt, use_smooth)
    oof_preds[name] = oof_vec

    # Persist immediately to data.json after every model finishes
    state["models"][name] = {
        "model_name": name,
        "target_mode": tgt,
        "best_cv_rmse": round(cv_mean, 5),
        "best_depth": extract_depth(chosen_params),
        "best_params": chosen_params,
    }
    save_state(state, STATE_FILE)

    depth_str = f"depth={extract_depth(chosen_params)}" if extract_depth(chosen_params) is not None else "no-depth"
    print(f"{name:13s} [{status:10s}] | CV RMSE: {cv_mean:.2f} | {depth_str} | params: {chosen_params}")

# Auto-tuned analytical models (GP + Empirical Bayes Ridge)
for name, build_fn, tgt in [
    ("GP_split",    build_gp,          "split"),
    ("GP_direct",   build_gp,          "rentals"),
    ("BAYES_split", build_bayes_ridge, "split"),
    ("BAYES_direct", build_bayes_ridge, "rentals"),
]:
    best_configs[name] = (build_fn, {}, tgt, True)
    cv_m, oof_v = eval_cv(lambda _: build_fn({}, tgt), target=tgt, use_smooth=True, return_oof=True)
    oof_preds[name] = oof_v
    state["models"][name] = {
        "model_name": name,
        "target_mode": tgt,
        "best_cv_rmse": round(cv_m, 5),
        "best_depth": None,
        "best_params": {},
    }
    save_state(state, STATE_FILE)
    print(f"{name:13s} [AUTO      ] | CV RMSE: {cv_m:.2f} | Auto-Tuned")


# ------------------------------------------------------------------ 7. Optimize Blend & Save Ensemble Info
def optimize_blend_weights(oof_dict, y_true):
    names = list(oof_dict.keys())
    P = np.column_stack([oof_dict[n] for n in names])

    def loss(w):
        w = w / np.sum(w)
        return root_mean_squared_error(y_true, P @ w) + 2.0 * np.sum(w ** 2)

    w0 = np.ones(len(names)) / len(names)
    res = minimize(loss, w0, method="SLSQP", bounds=[(0, 1)] * len(names))
    w_opt = res.x / np.sum(res.x)
    return dict(zip(names, w_opt))


def estimate_leaderboard_score(y_true, oof_pred, test_size, n_sim=1000, seed=42):
    rng = np.random.default_rng(seed)
    overall_oof = root_mean_squared_error(y_true, oof_pred)
    sim_scores = [
        root_mean_squared_error(
            y_true[idx := rng.choice(len(y_true), size=min(test_size, len(y_true)), replace=True)],
            oof_pred[idx]
        )
        for _ in range(n_sim)
    ]
    p10, p50, p90 = np.percentile(sim_scores, [10, 50, 90])
    print("\n================ LOCAL SCORE ESTIMATE ================")
    print(f"Overall OOF RMSE         : {overall_oof:.5f}")
    print(f"Simulated Median LB RMSE : {p50:.5f}")
    print(f"Expected LB Range (80%)  : {p10:.2f}  to  {p90:.2f}")
    print("======================================================")
    return overall_oof, p50


y_oof = np.concatenate([va_f["rentals"].to_numpy() for _, va_f, _, _ in folds])
weights = optimize_blend_weights(oof_preds, y_oof)
opt_oof_pred = sum(weights[n] * oof_preds[n] for n in weights)

print("\nOptimal Ensemble Weights:")
for n, w in sorted(weights.items(), key=lambda x: -x[1]):
    if w > 0.005:
        print(f"  {n:13s}: {w:.3f}")

overall_oof, median_lb = estimate_leaderboard_score(y_oof, opt_oof_pred, test_size=len(test))

state["ensemble"] = {
    "overall_oof_rmse": round(overall_oof, 5),
    "simulated_median_lb_rmse": round(median_lb, 5),
    "weights": {n: round(w, 5) for n, w in weights.items() if w > 0.001},
}
save_state(state, STATE_FILE)
print(f"\n[INFO] Saved all best depths, parameters, and ensemble weights to {STATE_FILE}")

# ------------------------------------------------------------------ 8. Final Fit & Save Candidate Submission
tr_full, te_full, nb_cols = add_weather_normalized_neighbors(lab, unl)
feats_full = BASE + nb_cols
smooth_feats_full = SMOOTH_BASE + [c for c in nb_cols if c.startswith("wnb_")]

final_blend = np.zeros(len(te_full))
for name, (build_fn, params, tgt, use_smooth) in best_configs.items():
    w = weights[name]
    if w <= 1e-4:
        continue
    cols = smooth_feats_full if use_smooth else feats_full
    if tgt == "split":
        pred = np.zeros(len(te_full))
        for sub_tgt in ("casual", "registered"):
            m = build_fn(params, tgt).fit(tr_full[cols], tr_full[sub_tgt])
            pred += np.clip(m.predict(te_full[cols]), 0, None)
    else:
        m = build_fn(params, tgt).fit(tr_full[cols], tr_full["rentals"])
        pred = np.clip(m.predict(te_full[cols]), 0, None)
    final_blend += w * pred

unl["rentals"] = np.clip(final_blend, 0, None)
submission = test[["row_id"]].merge(unl[["row_id", "rentals"]], on="row_id", how="left")
assert submission["rentals"].notna().all() and len(submission) == len(test)

oof_tag = int(round(overall_oof))
out_path = f"{PATH}/submission_oof_{oof_tag}.csv"
submission.to_csv(out_path, index=False)
print(f"Saved candidate submission to: {out_path}")