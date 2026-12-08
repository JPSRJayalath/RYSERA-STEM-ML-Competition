import json
import os
import warnings

warnings.filterwarnings("ignore")

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge, BayesianRidge, HuberRegressor, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline, make_pipeline

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

PATH = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition/datasets"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v4.json")
SEEDS = (42, 101, 2024, 777, 999)

# Extreme shutdown days (Hurricane Sandy: 2012-10-29 had 22 rentals, 2012-10-30 had 1,096)
# Excluded from neighbor pools & GP residualizer, downweighted in training,
# and tracked separately in CV reporting (both full OOF and storm-free OOF).
STORM_DATES = {pd.Timestamp("2012-10-29"), pd.Timestamp("2012-10-30")}


def _sqrt_pos(y):
    return np.sqrt(np.clip(y, 0.0, None))


def _sq_pos(y):
    return np.square(np.clip(y, 0.0, None))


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

# Explicit high-impact weekday flags (Sat vs Sun differs by ~508 rentals; Fri vs Mon by ~330)
full["is_mon"] = (full["dow"] == 0).astype(float)
full["is_fri"] = (full["dow"] == 4).astype(float)
full["is_sat"] = (full["dow"] == 5).astype(float)
full["is_sun"] = (full["dow"] == 6).astype(float)
full["is_weekend"] = (full["dow"] >= 5).astype(float)

full["doy_sin"] = np.sin(2 * np.pi * full["doy"] / 365.25)
full["doy_cos"] = np.cos(2 * np.pi * full["doy"] / 365.25)
full["doy_sin2"] = np.sin(4 * np.pi * full["doy"] / 365.25)
full["doy_cos2"] = np.cos(4 * np.pi * full["doy"] / 365.25)
full["dow_sin"] = np.sin(2 * np.pi * full["dow"] / 7)
full["dow_cos"] = np.cos(2 * np.pi * full["dow"] / 7)

# Calendar effects around Christmas/New Year, Thanksgiving, and holiday bridges
full["is_xmas_week"] = (
    ((full["month"] == 12) & (full["date"].dt.day >= 24))
    | ((full["month"] == 1) & (full["date"].dt.day <= 2))
).astype(float)
full["is_holiday_adj"] = (
    (full["is_holiday"].shift(1).fillna(0) == 1)
    | (full["is_holiday"].shift(-1).fillna(0) == 1)
).astype(float)
full["is_bridge_day"] = (
    (full["is_workingday"] == 1) & (full["is_holiday_adj"] == 1) & ((full["dow"] == 0) | (full["dow"] == 4))
).astype(float)

# Non-linear weather comfort & threshold features
full["temp_diff"] = full["feels_like_c"] - full["temp_c"]
full["temp_sq"] = full["temp_c"] ** 2
full["temp_hum"] = full["temp_c"] * full["humidity_pct"]
full["ideal_temp"] = np.exp(-0.5 * ((full["temp_c"] - 24.0) / 8.0) ** 2)
full["temp_over_28"] = np.maximum(0.0, full["temp_c"] - 28.0)
full["temp_under_5"] = np.maximum(0.0, 5.0 - full["temp_c"])
full["hum_over_75"] = np.maximum(0.0, full["humidity_pct"] - 75.0)
full["wind_over_18"] = np.maximum(0.0, full["wind_speed"] - 18.0)
full["discomfort"] = full["humidity_pct"] * full["wind_speed"] / 100.0

for c in ("temp_c", "wcode", "humidity_pct", "wind_speed"):
    full[f"{c}_prev"] = full[c].shift(1).bfill()
    full[f"{c}_next"] = full[c].shift(-1).ffill()
    full[f"{c}_roll3"] = full[c].rolling(3, center=True, min_periods=1).mean()
    full[f"{c}_roll7"] = full[c].rolling(7, center=True, min_periods=1).mean()
full["temp_change"] = full["temp_c"] - full["temp_c_prev"]
full["temp_vs_roll7"] = full["temp_c"] - full["temp_c_roll7"]
# Rebound day: clear today right after bad weather yesterday
full["clear_after_bad"] = ((full["wcode"] == 0) & (full["wcode_prev"] >= 1.5)).astype(float)

BASE = [
    "t", "year", "month", "dow", "is_mon", "is_fri", "is_sat", "is_sun", "is_weekend",
    "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_holiday", "is_workingday", "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "clear_after_bad", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "temp_change", "temp_vs_roll7", "temp_diff", "temp_sq", "temp_hum",
    "ideal_temp", "temp_over_28", "temp_under_5", "hum_over_75", "wind_over_18", "discomfort",
] + [
    f"{c}_{s}"
    for c in ("temp_c", "wcode", "humidity_pct", "wind_speed")
    for s in ("prev", "next", "roll3", "roll7")
]

SMOOTH_BASE = [
    "t", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_mon", "is_fri", "is_sat", "is_sun", "is_holiday", "is_workingday",
    "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "clear_after_bad", "temp_c", "humidity_pct", "wind_speed",
    "ideal_temp", "hum_over_75", "temp_over_28", "temp_vs_roll7",
]


def sample_weights(df):
    """Downweight Hurricane Sandy shutdown days during training so RMSE loss doesn't distort normal weather."""
    w = np.ones(len(df), dtype=float)
    w[df["date"].isin(STORM_DATES).to_numpy()] = 0.10
    return w


def fit_with_weights(model, X, y, w):
    """Route sample_weight cleanly into Pipelines, TransformedTargetRegressors, and raw estimators."""
    if isinstance(model, TransformedTargetRegressor):
        inner = model.regressor
        if isinstance(inner, Pipeline):
            last_step = inner.steps[-1][0]
            try:
                return model.fit(X, y, **{f"{last_step}__sample_weight": w})
            except (TypeError, ValueError):
                return model.fit(X, y)
        try:
            return model.fit(X, y, sample_weight=w)
        except (TypeError, ValueError):
            return model.fit(X, y)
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


def add_kernel_weather_neighbors(tr, te, inner_splits=5):
    """
    Upgraded v4 leak-free weather-normalized temporal features:
    1. Stronger 3-model base weather ensemble (CatBoost + LightGBM + Spline-Ridge) via inner 5-fold OOF CV.
    2. Exponentially time-decayed kernel averages (additive & multiplicative) across all days,
       same workingday, and exact same weekday.
    3. Learned 1D+weekday Temporal Gaussian Process on the weather-normalized residuals (gp_res_*),
       automatically learning the true temporal correlation length scale.
    """
    tr_out = tr.copy().reset_index(drop=True)
    te_out = te.copy().reset_index(drop=True)

    inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=42)
    base_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ("casual", "registered")}
    base_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ("casual", "registered")}
    w_tr_all = sample_weights(tr_out)

    for tgt in ("casual", "registered"):
        for itr, iva in inner_kf.split(tr_out):
            X_itr, y_itr, w_itr = tr_out.iloc[itr][BASE], tr_out.iloc[itr][tgt], w_tr_all[itr]
            X_iva = tr_out.iloc[iva][BASE]
            Xs_itr = tr_out.iloc[itr][SMOOTH_BASE]
            Xs_iva = tr_out.iloc[iva][SMOOTH_BASE]

            m_cat = CatBoostRegressor(
                loss_function="Poisson" if tgt == "casual" else "RMSE",
                iterations=700,
                learning_rate=0.03,
                depth=4,
                l2_leaf_reg=6.0,
                random_seed=42,
                verbose=0,
            ).fit(X_itr, y_itr, sample_weight=w_itr)

            m_lgb = LGBMRegressor(
                objective="poisson" if tgt == "casual" else "regression",
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=12,
                min_child_samples=12,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            ).fit(X_itr, y_itr, sample_weight=w_itr)

            m_spl = make_pipeline(
                StandardScaler(),
                SplineTransformer(n_knots=6, degree=2, include_bias=False),
                Ridge(alpha=40.0),
            )
            m_spl.fit(Xs_itr, y_itr, ridge__sample_weight=w_itr)

            p_iva = (
                0.45 * np.clip(m_cat.predict(X_iva), 1.0, None)
                + 0.30 * np.clip(m_lgb.predict(X_iva), 1.0, None)
                + 0.25 * np.clip(m_spl.predict(Xs_iva), 1.0, None)
            )
            p_te = (
                0.45 * np.clip(m_cat.predict(te_out[BASE]), 1.0, None)
                + 0.30 * np.clip(m_lgb.predict(te_out[BASE]), 1.0, None)
                + 0.25 * np.clip(m_spl.predict(te_out[SMOOTH_BASE]), 1.0, None)
            )
            base_tr[tgt][iva] = p_iva
            base_te[tgt] += p_te / inner_splits

    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()
    tr_t = tr_out["t"].to_numpy(float)
    tr_wd = tr_out["is_workingday"].to_numpy()
    tr_dow = tr_out["dow"].to_numpy()

    # Temporal GP residual smoother (fit inner OOF on non-storm train rows so zero leakage!)
    gp_cols = ["t", "is_workingday", "dow_sin", "dow_cos"]
    gp_res_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ("casual", "registered")}
    gp_res_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ("casual", "registered")}

    for tgt in ("casual", "registered"):
        res_all = np.clip(tr_out[tgt].to_numpy(float) - base_tr[tgt], -1800.0, 1800.0)
        for itr, iva in inner_kf.split(tr_out):
            clean_itr = itr[~is_storm[itr]]
            gp_m = make_pipeline(
                StandardScaler(),
                GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0) * Matern(length_scale=0.15, nu=1.5) + WhiteKernel(noise_level=0.5),
                    normalize_y=True,
                    random_state=42,
                ),
            )
            gp_m.fit(tr_out.iloc[clean_itr][gp_cols], res_all[clean_itr])
            gp_res_tr[tgt][iva] = gp_m.predict(tr_out.iloc[iva][gp_cols])
            gp_res_te[tgt] += gp_m.predict(te_out[gp_cols]) / inner_splits

    def _weighted_avg(W, vals):
        W_sum = W.sum(axis=1)
        return np.divide(W @ vals, W_sum, out=np.full(W.shape[0], np.nan), where=W_sum > 1e-12)

    def _compute(df, df_base, df_gp_res, exclude_self):
        feats = {}
        df_t = df["t"].to_numpy(float)
        d = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d[d == 0] = np.inf
        d[:, is_storm] = np.inf

        same_wd = df["is_workingday"].to_numpy()[:, None] == tr_wd[None, :]
        same_dow = df["dow"].to_numpy()[:, None] == tr_dow[None, :]
        d_wd = np.where(same_wd, d, np.inf)
        d_dow = np.where(same_dow, d, np.inf)

        for tgt in ("casual", "registered"):
            yr = tr_out[tgt].to_numpy(float)
            b_tr = np.clip(base_tr[tgt], 10.0, None)
            b_df = np.clip(df_base[tgt], 10.0, None)

            res_add = np.clip(yr - b_tr, -1800.0, 1800.0)
            res_mul = np.clip(yr / b_tr, 0.45, 1.85)

            feats[f"base_oof_{tgt}"] = b_df
            feats[f"gp_res_pred_{tgt}"] = b_df + df_gp_res[tgt]

            kernel_specs = [
                ("all", d, (2.5, 7.0, 21.0)),
                ("wd", d_wd, (4.0, 14.0)),
                ("dow", d_dow, (10.0, 28.0)),
            ]
            for tag, dist, taus in kernel_specs:
                for tau in taus:
                    W = np.exp(-dist / tau)
                    W = np.where(np.isfinite(dist), W, 0.0)
                    avg_add = np.nan_to_num(_weighted_avg(W, res_add), nan=0.0)
                    avg_mul = np.nan_to_num(_weighted_avg(W, res_mul), nan=1.0)
                    feats[f"kadd_{tgt}_{tag}_{tau}"] = b_df + avg_add
                    feats[f"kmul_{tgt}_{tag}_{tau}"] = b_df * avg_mul

            order_wd = np.argsort(d_wd, axis=1)[:, :5]
            valid_wd = np.isfinite(np.take_along_axis(d_wd, order_wd, axis=1))
            med_res = np.nanmedian(np.where(valid_wd, res_add[order_wd], np.nan), axis=1)
            feats[f"med_wd5_{tgt}"] = b_df + np.nan_to_num(med_res, nan=0.0)

        # Total-rentals combined base features (helps direct total-rental models)
        feats["base_oof_total"] = feats["base_oof_casual"] + feats["base_oof_registered"]
        feats["gp_res_pred_total"] = feats["gp_res_pred_casual"] + feats["gp_res_pred_registered"]
        feats["kadd_total_all_7"] = feats["kadd_casual_all_7.0"] + feats["kadd_registered_all_7.0"]
        feats["kmul_total_all_7"] = feats["kmul_casual_all_7.0"] + feats["kmul_registered_all_7.0"]
        return pd.DataFrame(feats, index=df.index)

    tr_nb = _compute(tr_out, base_tr, gp_res_tr, exclude_self=True)
    te_nb = _compute(te_out, base_te, gp_res_te, exclude_self=False)
    return pd.concat([tr_out, tr_nb], axis=1), pd.concat([te_out, te_nb], axis=1), list(tr_nb.columns)


# ------------------------------------------------------------------ 3. Precompute CV Folds (5x3 = 15 folds)
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

folds = []
for tr_idx, va_idx in rkf.split(lab):
    tr_f, va_f, nb_cols = add_kernel_weather_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx])
    feats = BASE + nb_cols
    smooth_feats = SMOOTH_BASE + nb_cols
    folds.append((tr_f, va_f, feats, smooth_feats))

print(f"Precomputed {len(folds)} leak-free v4 CV folds (5-fold x 3 repeats).\n")


def eval_target_cv(build_fn, target_col, use_smooth=False, return_oof=False):
    rmses, oof_list = [], []
    for tr_f, va_f, feats, smooth_feats in folds:
        cols = smooth_feats if use_smooth else feats
        w = sample_weights(tr_f)
        m = fit_with_weights(build_fn(target_col, 42), tr_f[cols], tr_f[target_col], w)
        pred = np.clip(m.predict(va_f[cols]), 0, None)
        rmses.append(root_mean_squared_error(va_f[target_col], pred))
        oof_list.append(pred)
    if return_oof:
        return float(np.mean(rmses)), np.concatenate(oof_list)
    return float(np.mean(rmses))


# ------------------------------------------------------------------ 4. High-Performing Diverse Model Builders
def build_cat(params, tgt, seed=42):
    loss = "Poisson" if tgt == "casual" else "RMSE"
    p = {**params, "loss_function": loss, "random_seed": seed, "verbose": 0}
    return CatBoostRegressor(**p)


def build_lgb(params, tgt, seed=42):
    obj = "poisson" if tgt == "casual" else "regression"
    p = {**params, "objective": obj, "subsample_freq": 1, "random_state": seed, "verbose": -1}
    return LGBMRegressor(**p)


def build_xgb(params, tgt, seed=42):
    obj = "reg:tweedie" if tgt == "casual" else "reg:squarederror"
    p = {**params, "objective": obj, "random_state": seed, "n_jobs": -1}
    if obj != "reg:tweedie":
        p.pop("tweedie_variance_power", None)
    return XGBRegressor(**p)


def build_spline(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=params["degree"], include_bias=False),
        Ridge(alpha=params["alpha"]),
    )


def build_huber(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        HuberRegressor(alpha=params["alpha"], epsilon=params["epsilon"], max_iter=1000),
    )


def build_enet(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=5000, random_state=seed),
    )


def build_krr_rbf(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
    )


def build_krr_lap(params, tgt, seed=42):
    # Laplacian (L1-distance) kernel handles sharp weather/holiday jumps better than RBF
    return make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=params["alpha"], kernel="laplacian", gamma=params["gamma"]),
    )


def build_svr(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
    )


def build_svr_sqrt(params, tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_sqrt_pos,
        inverse_func=_sq_pos,
        check_inverse=False,
    )


def build_krr_sqrt(params, tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
        ),
        func=_sqrt_pos,
        inverse_func=_sq_pos,
        check_inverse=False,
    )


def build_gp(params, tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=2.5, nu=1.5)
            + RBF(length_scale=2.0)
            + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=seed,
        ),
    )


def build_bayes_ridge(params, tgt, seed=42):
    return make_pipeline(StandardScaler(), BayesianRidge())


# ------------------------------------------------------------------ 5. Optuna Objectives
def tune_cat(trial, tgt):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 1400, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "random_strength": trial.suggest_float("random_strength", 0.5, 4.0),
    }
    return eval_target_cv(lambda t, s: build_cat(params, t, s), tgt)


def tune_lgb(trial, tgt):
    max_depth = trial.suggest_int("max_depth", 2, 6)
    max_leaves = min(24, 2 ** max_depth)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": max_depth,
        "num_leaves": trial.suggest_int("num_leaves", 4, max_leaves),
        "min_child_samples": trial.suggest_int("min_child_samples", 8, 30),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
    }
    return eval_target_cv(lambda t, s: build_lgb(params, t, s), tgt)


def tune_xgb(trial, tgt):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 25),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
    }
    if tgt == "casual":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.55)
    return eval_target_cv(lambda t, s: build_xgb(params, t, s), tgt)


def tune_spline(trial, tgt):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 5.0, 5000.0, log=True),
    }
    return eval_target_cv(lambda t, s: build_spline(params, t, s), tgt, use_smooth=True)


def tune_huber(trial, tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 0.1, 500.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.15, 2.0),
    }
    return eval_target_cv(lambda t, s: build_huber(params, t, s), tgt, use_smooth=True)


def tune_enet(trial, tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 0.05, 200.0, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
    }
    return eval_target_cv(lambda t, s: build_enet(params, t, s), tgt, use_smooth=True)


def tune_krr_rbf(trial, tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.08, log=True),
    }
    return eval_target_cv(lambda t, s: build_krr_rbf(params, t, s), tgt, use_smooth=True)


def tune_krr_lap(trial, tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_target_cv(lambda t, s: build_krr_lap(params, t, s), tgt, use_smooth=True)


def tune_svr(trial, tgt):
    params = {
        "C": trial.suggest_float("C", 30.0, 5000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.0, 120.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_target_cv(lambda t, s: build_svr(params, t, s), tgt, use_smooth=True)


def tune_svr_sqrt(trial, tgt):
    params = {
        "C": trial.suggest_float("C", 1.0, 300.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.05, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_target_cv(lambda t, s: build_svr_sqrt(params, t, s), tgt, use_smooth=True)


def tune_krr_sqrt(trial, tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.08, log=True),
    }
    return eval_target_cv(lambda t, s: build_krr_sqrt(params, t, s), tgt, use_smooth=True)


# ------------------------------------------------------------------ 6. Tune Target-Specific & Direct Models
# Dropped zero-weight HGB & ET; focused on winning kernel/smooth/sqrt + top GBDT models
TARGET_TUNERS = {
    "casual": [
        ("SVR",      tune_svr,      build_svr,      True,  25),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  25),
        ("KRR_RBF",  tune_krr_rbf,  build_krr_rbf,  True,  25),
        ("KRR_LAP",  tune_krr_lap,  build_krr_lap,  True,  25),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  25),
        ("LGB",      tune_lgb,      build_lgb,      False, 22),
        ("XGB",      tune_xgb,      build_xgb,      False, 22),
        ("HUBER",    tune_huber,    build_huber,    True,  20),
        ("SPLINE",   tune_spline,   build_spline,   True,  20),
    ],
    "registered": [
        ("KRR_RBF",  tune_krr_rbf,  build_krr_rbf,  True,  25),
        ("KRR_LAP",  tune_krr_lap,  build_krr_lap,  True,  25),
        ("SVR",      tune_svr,      build_svr,      True,  25),
        ("HUBER",    tune_huber,    build_huber,    True,  20),
        ("ENET",     tune_enet,     build_enet,     True,  20),
        ("SPLINE",   tune_spline,   build_spline,   True,  20),
        ("CAT",      tune_cat,      build_cat,      False, 22),
        ("XGB",      tune_xgb,      build_xgb,      False, 22),
    ],
    "rentals": [
        ("KRR_RBF",  tune_krr_rbf,  build_krr_rbf,  True,  25),
        ("KRR_LAP",  tune_krr_lap,  build_krr_lap,  True,  25),
        ("SVR",      tune_svr,      build_svr,      True,  25),
        ("CAT",      tune_cat,      build_cat,      False, 22),
    ],
}

AUTO_MODELS = [
    ("GP",    build_gp,          True),
    ("BAYES", build_bayes_ridge, True),
]

state = load_saved_state(STATE_FILE)
best_configs = {"casual": {}, "registered": {}, "rentals": {}}
oof_preds = {"casual": {}, "registered": {}, "rentals": {}}

for tgt in ("casual", "registered", "rentals"):
    print(f"================ TUNING TARGET: {tgt.upper()} ================")
    for base_name, tune_fn, build_fn, use_smooth, n_trials in TARGET_TUNERS[tgt]:
        key = f"{base_name}_{tgt}"
        prev_entry = state["models"].get(key)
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
            print(f"[WARN] {key} produced no valid trials. Skipping.")
            continue

        chosen_params = study.best_params if study.best_value <= prev_rmse else prev_params
        cv_mean, oof_vec = eval_target_cv(
            lambda t, s: build_fn(chosen_params, t, s),
            tgt,
            use_smooth=use_smooth,
            return_oof=True,
        )

        best_configs[tgt][base_name] = (build_fn, chosen_params, use_smooth)
        oof_preds[tgt][base_name] = oof_vec
        state["models"][key] = {"best_cv_rmse": round(cv_mean, 5), "best_params": chosen_params}
        save_state(state, STATE_FILE)
        print(f"  {key:20s} | CV RMSE: {cv_mean:.2f}")

    for base_name, build_fn, use_smooth in AUTO_MODELS:
        key = f"{base_name}_{tgt}"
        cv_m, oof_v = eval_target_cv(
            lambda t, s: build_fn({}, t, s),
            tgt,
            use_smooth=use_smooth,
            return_oof=True,
        )
        best_configs[tgt][base_name] = (build_fn, {}, use_smooth)
        oof_preds[tgt][base_name] = oof_v
        state["models"][key] = {"best_cv_rmse": round(cv_m, 5), "best_params": {}}
        save_state(state, STATE_FILE)
        print(f"  {key:20s} | CV RMSE: {cv_m:.2f} (Auto)")
    print()


# ------------------------------------------------------------------ 7. Joint Total-Rentals Optimization + Diagnostics
y_total_oof = np.concatenate([va_f["rentals"].to_numpy() for _, va_f, _, _ in folds])
dates_oof = np.concatenate([va_f["date"].to_numpy() for _, va_f, _, _ in folds])
is_clean_oof = ~pd.Series(dates_oof).isin(STORM_DATES).to_numpy()

cas_names = list(oof_preds["casual"].keys())
reg_names = list(oof_preds["registered"].keys())
dir_names = list(oof_preds["rentals"].keys())

P_cas = np.column_stack([oof_preds["casual"][n] for n in cas_names])
P_reg = np.column_stack([oof_preds["registered"][n] for n in reg_names])
P_dir = np.column_stack([oof_preds["rentals"][n] for n in dir_names])

n_c, n_r, n_d = len(cas_names), len(reg_names), len(dir_names)


def unpack_weights(theta):
    wc = theta[:n_c]
    wr = theta[n_c : n_c + n_r]
    wd = theta[n_c + n_r : n_c + n_r + n_d]
    alpha_split = theta[-1]  # fraction on (casual + registered) vs direct rentals
    wc = wc / np.sum(wc)
    wr = wr / np.sum(wr)
    wd = wd / np.sum(wd)
    return wc, wr, wd, alpha_split


def joint_loss(theta):
    wc, wr, wd, alpha = unpack_weights(theta)
    pred = alpha * (P_cas @ wc + P_reg @ wr) + (1.0 - alpha) * (P_dir @ wd)
    # Optimize on storm-free OOF so Hurricane Sandy doesn't distort ensemble weights
    rmse_clean = root_mean_squared_error(y_total_oof[is_clean_oof], pred[is_clean_oof])
    reg = 12.0 * (np.sum(wc ** 2) + np.sum(wr ** 2) + np.sum(wd ** 2))
    return rmse_clean + reg


theta0 = np.concatenate([
    np.ones(n_c) / n_c,
    np.ones(n_r) / n_r,
    np.ones(n_d) / n_d,
    [0.75],
])
bounds = [(0.0, 1.0)] * (n_c + n_r + n_d) + [(0.3, 1.0)]
res = minimize(joint_loss, theta0, method="SLSQP", bounds=bounds)
wc_opt, wr_opt, wd_opt, alpha_opt = unpack_weights(res.x)

joint_oof_pred = alpha_opt * (P_cas @ wc_opt + P_reg @ wr_opt) + (1.0 - alpha_opt) * (P_dir @ wd_opt)
joint_oof_int = np.rint(np.clip(joint_oof_pred, 0, None))

overall_oof = root_mean_squared_error(y_total_oof, joint_oof_int)
clean_oof = root_mean_squared_error(y_total_oof[is_clean_oof], joint_oof_int[is_clean_oof])

print("================ JOINT ENSEMBLE WEIGHTS ================")
print(f"Split (casual+registered) share: {alpha_opt:.3f} | Direct rentals share: {1.0 - alpha_opt:.3f}")
print("\nCasual weights:")
for n, w in sorted(zip(cas_names, wc_opt), key=lambda x: -x[1]):
    if w > 0.01:
        print(f"  {n:10s}: {w:.3f}")
print("\nRegistered weights:")
for n, w in sorted(zip(reg_names, wr_opt), key=lambda x: -x[1]):
    if w > 0.01:
        print(f"  {n:10s}: {w:.3f}")
print("\nDirect rentals weights:")
for n, w in sorted(zip(dir_names, wd_opt), key=lambda x: -x[1]):
    if w > 0.01:
        print(f"  {n:10s}: {w:.3f}")

print("\n========================================================")
print(f"Full Leak-Free OOF RMSE (incl. Sandy) : {overall_oof:.2f}")
print(f"Storm-Free OOF RMSE (mirrors Kaggle)  : {clean_oof:.2f}")
print("========================================================")

# Print top 12 worst OOF dates (averaged across the 3 repeats) for error analysis
oof_df = pd.DataFrame({
    "date": dates_oof,
    "actual": y_total_oof,
    "pred": joint_oof_int,
}).groupby("date", as_index=False).mean()
oof_df["abs_err"] = np.abs(oof_df["actual"] - oof_df["pred"])
oof_df = oof_df.merge(lab[["date", "weekday", "weather", "temp_c", "humidity_pct", "is_holiday"]], on="date", how="left")
print("\nTop 12 Worst OOF Error Dates:")
print(
    oof_df.nlargest(12, "abs_err")[
        ["date", "weekday", "weather", "temp_c", "humidity_pct", "is_holiday", "actual", "pred", "abs_err"]
    ].to_string(index=False)
)

state["ensemble"] = {
    "full_oof_rmse_int": round(overall_oof, 5),
    "storm_free_oof_rmse_int": round(clean_oof, 5),
    "alpha_split": round(float(alpha_opt), 5),
    "casual_weights": {n: round(float(w), 5) for n, w in zip(cas_names, wc_opt) if w > 0.001},
    "registered_weights": {n: round(float(w), 5) for n, w in zip(reg_names, wr_opt) if w > 0.001},
    "direct_weights": {n: round(float(w), 5) for n, w in zip(dir_names, wd_opt) if w > 0.001},
}
save_state(state, STATE_FILE)


# ------------------------------------------------------------------ 8. Multi-Seed Final Fit & Integer Submission
tr_full, te_full, nb_cols = add_kernel_weather_neighbors(lab, unl)
feats_full = BASE + nb_cols
smooth_feats_full = SMOOTH_BASE + nb_cols
w_full = sample_weights(tr_full)


def predict_target_group(tgt, names, weights_arr):
    blend = np.zeros(len(te_full), dtype=float)
    for name, w in zip(names, weights_arr):
        if w <= 1e-4:
            continue
        build_fn, params, use_smooth = best_configs[tgt][name]
        cols = smooth_feats_full if use_smooth else feats_full
        seed_pred = np.zeros(len(te_full), dtype=float)
        for seed in SEEDS:
            m = fit_with_weights(build_fn(params, tgt, seed), tr_full[cols], tr_full[tgt], w_full)
            seed_pred += np.clip(m.predict(te_full[cols]), 0, None) / len(SEEDS)
        blend += w * seed_pred
    return blend


pred_cas = predict_target_group("casual", cas_names, wc_opt)
pred_reg = predict_target_group("registered", reg_names, wr_opt)
pred_dir = predict_target_group("rentals", dir_names, wd_opt)

final_pred = alpha_opt * (pred_cas + pred_reg) + (1.0 - alpha_opt) * pred_dir

# Round to nearest non-negative integer so predictions are whole counts (e.g., 2548 not 2548.2243)
unl["rentals"] = np.rint(np.clip(final_pred, 0, None)).astype(int)
submission = test[["row_id"]].merge(unl[["row_id", "rentals"]], on="row_id", how="left")
assert submission["rentals"].notna().all() and len(submission) == len(test)
submission["rentals"] = submission["rentals"].astype(int)

oof_tag = int(round(clean_oof))
out_path = f"{PATH}/submission_v4_clean_oof_{oof_tag}.csv"
submission.to_csv(out_path, index=False)
print(f"\nSaved integer submission to: {out_path}")
print(submission.head())