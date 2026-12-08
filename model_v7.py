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
from sklearn.ensemble import HistGradientBoostingRegressor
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
PATH_OUT = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition/predictions"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v7.json")
SEEDS = (42, 101, 2024, 777, 999, 13, 314)

# Extreme hurricane shutdown days in Washington, DC:
# - 2011-08-27: Hurricane Irene (1,115 rentals; adjacent to test day 2011-08-26)
# - 2012-10-29 & 2012-10-30: Hurricane Sandy (22 & 1,096 rentals; adjacent to test days 2012-10-27 & 2012-11-01)
STORM_DATES = {
    pd.Timestamp("2011-08-27"),
    pd.Timestamp("2012-10-29"),
    pd.Timestamp("2012-10-30"),
}


def _sqrt_pos(y):
    return np.sqrt(np.clip(y, 0.0, None))


def _sq_pos(y):
    return np.square(np.clip(y, 0.0, None))


def _log1p_pos(y):
    return np.log1p(np.clip(y, 0.0, None))


def _expm1_pos(y):
    return np.clip(np.expm1(np.clip(y, -1.0, 12.0)), 0.0, None)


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


# ------------------------------------------------------------------ 1. Load & Forensic Clean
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

# Fix sensor glitch on 2012-08-17 (temp_c=26.0, feels_like_c=0.0 -> -26C anomaly)
glitch_mask = (
    full["temp_c"].notna()
    & full["feels_like_c"].notna()
    & ((full["feels_like_c"] - full["temp_c"]).abs() > 12.0)
)
full.loc[glitch_mask, "feels_like_c"] = np.nan

# Bidirectional linear fit between temp_c and feels_like_c on clean rows
valid_tf = full["temp_c"].notna() & full["feels_like_c"].notna()
slope_t, int_t = np.polyfit(full.loc[valid_tf, "feels_like_c"], full.loc[valid_tf, "temp_c"], 1)
slope_f, int_f = np.polyfit(full.loc[valid_tf, "temp_c"], full.loc[valid_tf, "feels_like_c"], 1)

missing_t = full["temp_c"].isna() & full["feels_like_c"].notna()
full.loc[missing_t, "temp_c"] = slope_t * full.loc[missing_t, "feels_like_c"] + int_t

missing_f = full["feels_like_c"].isna() & full["temp_c"].notna()
full.loc[missing_f, "feels_like_c"] = slope_f * full.loc[missing_f, "temp_c"] + int_f

# Weather-conditioned humidity imputation
weather_hum_med = full.groupby("weather")["humidity_pct"].transform("median")
hum_interp = full["humidity_pct"].interpolate(limit_direction="both")
missing_h = full["humidity_pct"].isna()
is_rain = full["weather"] == "light_rain_snow"
full.loc[missing_h & is_rain, "humidity_pct"] = weather_hum_med[missing_h & is_rain]
full.loc[missing_h & ~is_rain, "humidity_pct"] = (
    0.70 * weather_hum_med[missing_h & ~is_rain] + 0.30 * hum_interp[missing_h & ~is_rain]
)

for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = full[c].interpolate(limit_direction="both")


# ------------------------------------------------------------------ 2. Feature Engineering (v6 Core + Wet Streak)
full["t"] = (full["date"] - pd.Timestamp("2011-01-01")).dt.days
full["year"] = full["date"].dt.year - 2011
full["month"] = full["date"].dt.month
full["day"] = full["date"].dt.day
full["dow"] = full["date"].dt.day_of_week
full["doy"] = full["date"].dt.day_of_year
full["wcode"] = full["weather"].map({"clear": 0, "mist_cloudy": 1, "light_rain_snow": 2}).fillna(1)
full["is_bad_weather"] = (full["wcode"] == 2).astype(float)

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

# Split holidays by true behavior (Thanksgiving/Xmas crash vs Summer holiday surge)
is_thanksgiving = (full["month"] == 11) & (full["dow"] == 3) & (full["day"] >= 22) & (full["day"] <= 28)
is_xmas_ny = ((full["month"] == 12) & (full["day"] >= 24) & (full["day"] <= 26)) | (
    (full["month"] == 1) & (full["day"] <= 2)
)
full["is_family_holiday"] = (is_thanksgiving | is_xmas_ny).astype(float)
full["is_summer_holiday"] = ((full["is_holiday"] == 1) & (full["temp_c"] >= 20.0)).astype(float)

full["is_xmas_week"] = (
    ((full["month"] == 12) & (full["day"] >= 24))
    | ((full["month"] == 1) & (full["day"] <= 2))
).astype(float)
full["is_holiday_adj"] = (
    (full["is_holiday"].shift(1).fillna(0) == 1)
    | (full["is_holiday"].shift(-1).fillna(0) == 1)
).astype(float)
full["is_bridge_day"] = (
    (full["is_workingday"] == 1) & (full["is_holiday_adj"] == 1) & ((full["dow"] == 0) | (full["dow"] == 4))
).astype(float)

# Non-linear weather comfort, heatwave, & wet-severity features
full["temp_diff"] = full["feels_like_c"] - full["temp_c"]
full["temp_sq"] = full["temp_c"] ** 2
full["temp_hum"] = full["temp_c"] * full["humidity_pct"]
full["ideal_temp"] = np.exp(-0.5 * ((full["temp_c"] - 24.0) / 8.0) ** 2)
full["temp_over_28"] = np.maximum(0.0, full["temp_c"] - 28.0)
full["feels_over_32"] = np.maximum(0.0, full["feels_like_c"] - 32.0)
full["temp_under_5"] = np.maximum(0.0, 5.0 - full["temp_c"])
full["hum_over_75"] = np.maximum(0.0, full["humidity_pct"] - 75.0)
full["wind_over_18"] = np.maximum(0.0, full["wind_speed"] - 18.0)
full["discomfort"] = full["humidity_pct"] * full["wind_speed"] / 100.0
full["rain_x_hum"] = full["wcode"] * full["hum_over_75"]

for c in ("temp_c", "wcode", "humidity_pct", "wind_speed"):
    full[f"{c}_prev"] = full[c].shift(1).bfill()
    full[f"{c}_next"] = full[c].shift(-1).ffill()
    full[f"{c}_roll3"] = full[c].rolling(3, center=True, min_periods=1).mean()
    full[f"{c}_roll7"] = full[c].rolling(7, center=True, min_periods=1).mean()
full["temp_change"] = full["temp_c"] - full["temp_c_prev"]
full["temp_vs_roll7"] = full["temp_c"] - full["temp_c_roll7"]

BASE = [
    "t", "year", "month", "dow", "is_mon", "is_fri", "is_sat", "is_sun", "is_weekend",
    "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_holiday", "is_family_holiday", "is_summer_holiday", "is_workingday",
    "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "rain_x_hum", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "temp_change", "temp_vs_roll7", "temp_diff", "temp_sq", "temp_hum",
    "ideal_temp", "temp_over_28", "feels_over_32", "temp_under_5",
    "hum_over_75", "wind_over_18", "discomfort",
] + [
    f"{c}_{s}"
    for c in ("temp_c", "wcode", "humidity_pct", "wind_speed")
    for s in ("prev", "next", "roll3", "roll7")
]

SMOOTH_BASE = [
    "t", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_mon", "is_fri", "is_sat", "is_sun", "is_holiday", "is_family_holiday",
    "is_summer_holiday", "is_workingday", "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "rain_x_hum", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "ideal_temp", "hum_over_75", "temp_over_28", "feels_over_32", "temp_vs_roll7",
]


def sample_weights(df):
    """Downweight hurricane shutdown days during training so RMSE loss doesn't distort normal weather."""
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
    Upgraded v7 leak-free space-time weather-normalized neighbors:
    1. Pure-tree 3-model inner OOF base residualizer (CatBoost + LightGBM + HistGB) -> zero smooth-on-smooth leakage.
    2. Temporal exponential kernels (all, workingday, exact weekday) for additive & multiplicative residuals.
    3. 2D Space-Time + Weather-Similarity kernel (kwea_*): rainy/cold/hot test days borrow residuals from
       similar-weather days in the same season/year.
    4. Exact 52-week Year-over-Year kernel (kyoy_*): captures recurring annual DC events (Cherry Blossom,
       holidays, university calendar) from t +/- 364 days (86.3% coverage on test.csv!).
    5. Computes a clean leak-free anchor (anchor_casual / anchor_registered) for residual-target models.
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

            m_cat = CatBoostRegressor(
                loss_function="Poisson" if tgt == "casual" else "RMSE",
                iterations=650,
                learning_rate=0.03,
                depth=4,
                l2_leaf_reg=6.0,
                random_seed=42,
                verbose=0,
            ).fit(X_itr, y_itr, sample_weight=w_itr)

            m_lgb = LGBMRegressor(
                objective="poisson" if tgt == "casual" else "regression",
                n_estimators=450,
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

            m_hgb = HistGradientBoostingRegressor(
                loss="poisson" if tgt == "casual" else "squared_error",
                max_iter=300,
                learning_rate=0.03,
                max_leaf_nodes=12,
                min_samples_leaf=12,
                l2_regularization=3.0,
                random_state=42,
            ).fit(X_itr, y_itr, sample_weight=w_itr)

            p_iva = (
                0.45 * np.clip(m_cat.predict(X_iva), 1.0, None)
                + 0.30 * np.clip(m_lgb.predict(X_iva), 1.0, None)
                + 0.25 * np.clip(m_hgb.predict(X_iva), 1.0, None)
            )
            p_te = (
                0.45 * np.clip(m_cat.predict(te_out[BASE]), 1.0, None)
                + 0.30 * np.clip(m_lgb.predict(te_out[BASE]), 1.0, None)
                + 0.25 * np.clip(m_hgb.predict(te_out[BASE]), 1.0, None)
            )

            base_tr[tgt][iva] = p_iva
            base_te[tgt] += p_te / inner_splits

    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()
    tr_t = tr_out["t"].to_numpy(float)
    tr_wd = tr_out["is_workingday"].to_numpy()
    tr_dow = tr_out["dow"].to_numpy()
    tr_temp = tr_out["temp_c"].to_numpy(float)
    tr_hum = tr_out["humidity_pct"].to_numpy(float)
    tr_wcode = tr_out["wcode"].to_numpy(float)

    def _weighted_avg(W, vals):
        W_sum = W.sum(axis=1)
        return np.divide(W @ vals, W_sum, out=np.full(W.shape[0], np.nan), where=W_sum > 1e-12)

    def _compute(df, df_base, exclude_self):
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

        # 2D Space-Time + Weather-Similarity distance
        d_temp = np.abs(df["temp_c"].to_numpy(float)[:, None] - tr_temp[None, :])
        d_hum = np.abs(df["humidity_pct"].to_numpy(float)[:, None] - tr_hum[None, :])
        d_wc = (df["wcode"].to_numpy(float)[:, None] != tr_wcode[None, :]).astype(float)
        d_wea = (d / 45.0) + (d_temp / 6.0) + (d_hum / 12.0) + 1.8 * d_wc + 1.4 * (~same_wd).astype(float)
        if exclude_self:
            d_wea[d == np.inf] = np.inf
        d_wea[:, is_storm] = np.inf

        # Exact 52-week YoY distance (| |t_i - t_j| - 364 |)
        d_yoy = np.abs(d - 364.0)
        d_yoy = np.where(np.isfinite(d) & (d_yoy <= 28.0), d_yoy, np.inf)

        for tgt in ("casual", "registered"):
            yr = tr_out[tgt].to_numpy(float)
            b_tr = np.clip(base_tr[tgt], 10.0, None)
            b_df = np.clip(df_base[tgt], 10.0, None)

            res_add = np.clip(yr - b_tr, -1800.0, 1800.0)
            res_mul = np.clip(yr / b_tr, 0.45, 1.85)

            feats[f"base_oof_{tgt}"] = b_df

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

            # Weather-similarity kernel (tau=1.2 in normalized space-time-weather units)
            W_wea = np.where(np.isfinite(d_wea), np.exp(-d_wea / 1.2), 0.0)
            feats[f"kwea_add_{tgt}"] = b_df + np.nan_to_num(_weighted_avg(W_wea, res_add), nan=0.0)
            feats[f"kwea_mul_{tgt}"] = b_df * np.nan_to_num(_weighted_avg(W_wea, res_mul), nan=1.0)

            # 52-week Year-over-Year kernel (tau=5.0 days around t +/- 364)
            W_yoy = np.where(np.isfinite(d_yoy), np.exp(-d_yoy / 5.0), 0.0)
            feats[f"kyoy_mul_{tgt}"] = b_df * np.nan_to_num(_weighted_avg(W_yoy, res_mul), nan=1.0)

            order_wd = np.argsort(d_wd, axis=1)[:, :5]
            valid_wd = np.isfinite(np.take_along_axis(d_wd, order_wd, axis=1))
            med_res = np.nanmedian(np.where(valid_wd, res_add[order_wd], np.nan), axis=1)
            feats[f"med_wd5_{tgt}"] = b_df + np.nan_to_num(med_res, nan=0.0)

            # Clean local anchor for residual-target models (eliminates shrinkage toward global mean!)
            feats[f"anchor_{tgt}"] = (
                0.35 * feats[f"kadd_{tgt}_all_7.0"]
                + 0.35 * feats[f"kmul_{tgt}_all_7.0"]
                + 0.15 * feats[f"kwea_mul_{tgt}"]
                + 0.15 * feats[f"med_wd5_{tgt}"]
            )

        return pd.DataFrame(feats, index=df.index)

    tr_nb = _compute(tr_out, base_tr, exclude_self=True)
    te_nb = _compute(te_out, base_te, exclude_self=False)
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

print(f"Precomputed {len(folds)} leak-free v7 CV folds (5-fold x 3 repeats).\n")


def eval_subtarget_cv(build_fn, sub_tgt, use_smooth=False, is_residual=False, return_oof=False):
    rmses, oof_list = [], []
    anchor_col = f"anchor_{sub_tgt}"
    for tr_f, va_f, feats, smooth_feats in folds:
        cols = smooth_feats if use_smooth else feats
        w = sample_weights(tr_f)
        if is_residual:
            y_tr = tr_f[sub_tgt].to_numpy(float) - tr_f[anchor_col].to_numpy(float)
            m = fit_with_weights(build_fn(sub_tgt, 42), tr_f[cols], y_tr, w)
            pred = np.clip(va_f[anchor_col].to_numpy(float) + m.predict(va_f[cols]), 0, None)
        else:
            m = fit_with_weights(build_fn(sub_tgt, 42), tr_f[cols], tr_f[sub_tgt], w)
            pred = np.clip(m.predict(va_f[cols]), 0, None)
        clean_va = ~va_f["date"].isin(STORM_DATES).to_numpy()
        rmses.append(root_mean_squared_error(va_f[sub_tgt].to_numpy()[clean_va], pred[clean_va]))
        oof_list.append(pred)
    if return_oof:
        return float(np.mean(rmses)), np.concatenate(oof_list)
    return float(np.mean(rmses))


# ------------------------------------------------------------------ 4. Model Builders
def build_cat(params, sub_tgt, seed=42, is_residual=False):
    loss = "RMSE" if is_residual else ("Poisson" if sub_tgt == "casual" else "RMSE")
    p = {**params, "loss_function": loss, "random_seed": seed, "verbose": 0}
    return CatBoostRegressor(**p)


def build_lgb(params, sub_tgt, seed=42, is_residual=False):
    obj = "regression" if is_residual else ("poisson" if sub_tgt == "casual" else "regression")
    p = {**params, "objective": obj, "subsample_freq": 1, "random_state": seed, "verbose": -1}
    return LGBMRegressor(**p)


def build_xgb(params, sub_tgt, seed=42):
    obj = "reg:tweedie" if sub_tgt == "casual" else "reg:squarederror"
    p = {**params, "objective": obj, "random_state": seed, "n_jobs": -1}
    if obj != "reg:tweedie":
        p.pop("tweedie_variance_power", None)
    return XGBRegressor(**p)


def build_spline(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=params["n_knots"], degree=params["degree"], include_bias=False),
        Ridge(alpha=params["alpha"]),
    )


def build_huber(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        HuberRegressor(alpha=params["alpha"], epsilon=params["epsilon"], max_iter=1000),
    )


def build_enet(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=5000, random_state=seed),
    )


def build_ridge(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"]))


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


def build_svr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_sqrt_pos,
        inverse_func=_sq_pos,
        check_inverse=False,
    )


def build_krr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
        ),
        func=_sqrt_pos,
        inverse_func=_sq_pos,
        check_inverse=False,
    )


def build_svr_log(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_log1p_pos,
        inverse_func=_expm1_pos,
        check_inverse=False,
    )


def build_gp(params, sub_tgt, seed=42):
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


def build_bayes_ridge(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), BayesianRidge())


# ------------------------------------------------------------------ 5. Optuna Objectives
def tune_cat(trial, sub_tgt, is_residual=False):
    params = {
        "iterations": trial.suggest_int("iterations", 250, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 35.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "random_strength": trial.suggest_float("random_strength", 0.5, 4.0),
    }
    return eval_subtarget_cv(
        lambda t, s: build_cat(params, t, s, is_residual=is_residual), sub_tgt, is_residual=is_residual
    )


def tune_lgb(trial, sub_tgt, is_residual=False):
    max_depth = trial.suggest_int("max_depth", 2, 5)
    max_leaves = min(20, 2 ** max_depth)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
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
    return eval_subtarget_cv(
        lambda t, s: build_lgb(params, t, s, is_residual=is_residual), sub_tgt, is_residual=is_residual
    )


def tune_xgb(trial, sub_tgt):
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
    if sub_tgt == "casual":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.55)
    return eval_subtarget_cv(lambda t, s: build_xgb(params, t, s), sub_tgt)


def tune_spline(trial, sub_tgt):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 5.0, 5000.0, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_spline(params, t, s), sub_tgt, use_smooth=True)


def tune_huber(trial, sub_tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 0.1, 500.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.15, 2.0),
    }
    return eval_subtarget_cv(lambda t, s: build_huber(params, t, s), sub_tgt, use_smooth=True)


def tune_enet(trial, sub_tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 0.05, 200.0, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
    }
    return eval_subtarget_cv(lambda t, s: build_enet(params, t, s), sub_tgt, use_smooth=True)


def tune_ridge(trial, sub_tgt, is_residual=False):
    params = {
        "alpha": trial.suggest_float("alpha", 1.0, 5000.0, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_ridge(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual
    )


def tune_krr(trial, sub_tgt, is_residual=False):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 5.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.08, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_krr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual
    )


def tune_svr(trial, sub_tgt, is_residual=False):
    params = {
        "C": trial.suggest_float("C", 10.0, 5000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.0, 120.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_svr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual
    )


def tune_svr_sqrt(trial, sub_tgt):
    params = {
        "C": trial.suggest_float("C", 1.0, 300.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.05, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr_sqrt(params, t, s), sub_tgt, use_smooth=True)


def tune_krr_sqrt(trial, sub_tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.08, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_krr_sqrt(params, t, s), sub_tgt, use_smooth=True)


def tune_svr_log(trial, sub_tgt):
    params = {
        "C": trial.suggest_float("C", 0.5, 80.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.01, 0.4, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr_log(params, t, s), sub_tgt, use_smooth=True)


# ------------------------------------------------------------------ 6. Separate Tuning: Raw + Residual-Target + Transform Diversity
# Tuple: (name, tune_fn, build_fn, use_smooth, is_residual, n_trials)
TARGET_TUNERS = {
    "casual": [
        ("SVR",      tune_svr,      build_svr,      True,  False, 26),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, 26),
        ("SVR_LOG",  tune_svr_log,  build_svr_log,  True,  False, 24),
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True, True, 26),
        ("KRR",      tune_krr,      build_krr,      True,  False, 26),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, 26),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True, True, 26),
        ("LGB",      tune_lgb,      build_lgb,      False, False, 20),
        ("XGB",      tune_xgb,      build_xgb,      False, False, 20),
        ("HUBER",    tune_huber,    build_huber,    True,  False, 18),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, 18),
    ],
    "registered": [
        ("KRR",       tune_krr,     build_krr,      True,  False, 26),
        ("KRR_RES",   lambda tr, t: tune_krr(tr, t, True),   build_krr,   True,  True,  26),
        ("SVR",       tune_svr,     build_svr,      True,  False, 26),
        ("SVR_RES",   lambda tr, t: tune_svr(tr, t, True),   build_svr,   True,  True,  26),
        ("RIDGE_RES", lambda tr, t: tune_ridge(tr, t, True), build_ridge, True,  True,  20),
        ("HUBER",     tune_huber,   build_huber,    True,  False, 20),
        ("ENET",      tune_enet,    build_enet,     True,  False, 20),
        ("SPLINE",    tune_spline,  build_spline,   True,  False, 20),
        ("CAT",       tune_cat,     build_cat,      False, False, 20),
        ("CAT_RES",   lambda tr, t: tune_cat(tr, t, True),   lambda p, t, s: build_cat(p, t, s, True), False, True, 20),
        ("XGB",       tune_xgb,     build_xgb,      False, False, 20),
    ],
}

AUTO_MODELS = [
    ("GP",      build_gp,          True, False),
    ("GP_RES",  build_gp,          True, True),
    ("BAYES",   build_bayes_ridge, True, False),
]


def optimize_blend_weights(oof_dict, y_true, mask, l2_penalty=10.0):
    names = list(oof_dict.keys())
    P = np.column_stack([oof_dict[n][mask] for n in names])
    y_m = y_true[mask]

    def loss(w):
        w = w / np.sum(w)
        return root_mean_squared_error(y_m, P @ w) + l2_penalty * np.sum(w ** 2)

    w0 = np.ones(len(names)) / len(names)
    res = minimize(loss, w0, method="SLSQP", bounds=[(0, 1)] * len(names))
    w_opt = res.x / np.sum(res.x)
    return dict(zip(names, w_opt))


dates_oof = np.concatenate([va_f["date"].to_numpy() for _, va_f, _, _ in folds])
is_clean_oof = ~pd.Series(dates_oof).isin(STORM_DATES).to_numpy()

state = load_saved_state(STATE_FILE)
best_configs = {"casual": {}, "registered": {}}
oof_preds = {"casual": {}, "registered": {}}
blend_weights = {}
oof_blends = {}

for sub_tgt in ("casual", "registered"):
    print(f"================ TUNING TARGET: {sub_tgt.upper()} ================")
    for base_name, tune_fn, build_fn, use_smooth, is_res, n_trials in TARGET_TUNERS[sub_tgt]:
        key = f"{base_name}_{sub_tgt}"
        prev_entry = state["models"].get(key)
        prev_params = prev_entry.get("best_params") if prev_entry else None
        prev_rmse = prev_entry.get("best_cv_rmse", float("inf")) if prev_entry else float("inf")

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        if prev_params:
            study.enqueue_trial(prev_params)

        study.optimize(
            lambda trial: tune_fn(trial, sub_tgt),
            n_trials=n_trials,
            show_progress_bar=False,
            catch=(ValueError, FloatingPointError, np.linalg.LinAlgError),
        )

        if not any(t.value is not None for t in study.trials):
            print(f"[WARN] {key} produced no valid trials. Skipping.")
            continue

        chosen_params = study.best_params if study.best_value <= prev_rmse else prev_params
        cv_mean, oof_vec = eval_subtarget_cv(
            lambda t, s: build_fn(chosen_params, t, s),
            sub_tgt,
            use_smooth=use_smooth,
            is_residual=is_res,
            return_oof=True,
        )

        best_configs[sub_tgt][base_name] = (build_fn, chosen_params, use_smooth, is_res)
        oof_preds[sub_tgt][base_name] = oof_vec
        state["models"][key] = {"best_cv_rmse": round(cv_mean, 5), "best_params": chosen_params}
        save_state(state, STATE_FILE)
        print(f"  {key:22s} | Storm-Free CV RMSE: {cv_mean:.2f}")

    for base_name, build_fn, use_smooth, is_res in AUTO_MODELS:
        key = f"{base_name}_{sub_tgt}"
        cv_m, oof_v = eval_subtarget_cv(
            lambda t, s: build_fn({}, t, s),
            sub_tgt,
            use_smooth=use_smooth,
            is_residual=is_res,
            return_oof=True,
        )
        best_configs[sub_tgt][base_name] = (build_fn, {}, use_smooth, is_res)
        oof_preds[sub_tgt][base_name] = oof_v
        state["models"][key] = {"best_cv_rmse": round(cv_m, 5), "best_params": {}}
        save_state(state, STATE_FILE)
        print(f"  {key:22s} | Storm-Free CV RMSE: {cv_m:.2f} (Auto)")

    y_sub = np.concatenate([va_f[sub_tgt].to_numpy() for _, va_f, _, _ in folds])
    w_sub = optimize_blend_weights(oof_preds[sub_tgt], y_sub, is_clean_oof, l2_penalty=10.0)
    blend_weights[sub_tgt] = w_sub
    oof_blends[sub_tgt] = sum(w_sub[n] * oof_preds[sub_tgt][n] for n in w_sub)
    sub_clean_rmse = root_mean_squared_error(y_sub[is_clean_oof], oof_blends[sub_tgt][is_clean_oof])
    print(f"--> {sub_tgt.upper()} Storm-Free Blend OOF RMSE: {sub_clean_rmse:.2f}")
    for n, w in sorted(w_sub.items(), key=lambda x: -x[1]):
        if w > 0.01:
            print(f"    {n:10s}: {w:.3f}")
    print()

y_total_oof = np.concatenate([va_f["rentals"].to_numpy() for _, va_f, _, _ in folds])
total_oof_pred = oof_blends["casual"] + oof_blends["registered"]
total_oof_int = np.rint(np.clip(total_oof_pred, 0, None))
overall_oof = root_mean_squared_error(y_total_oof, total_oof_int)
clean_oof = root_mean_squared_error(y_total_oof[is_clean_oof], total_oof_int[is_clean_oof])

print("========================================================")
print(f"Full Leak-Free OOF RMSE (incl. storms) : {overall_oof:.2f}")
print(f"Storm-Free OOF RMSE (mirrors Kaggle)   : {clean_oof:.2f}")
print("========================================================")

oof_df = pd.DataFrame({
    "date": dates_oof,
    "actual": y_total_oof,
    "pred": total_oof_int,
}).groupby("date", as_index=False).mean()
oof_df["abs_err"] = np.abs(oof_df["actual"] - oof_df["pred"])
oof_df = oof_df.merge(lab[["date", "weekday", "weather", "temp_c", "humidity_pct", "is_holiday"]], on="date", how="left")
print("\nTop 10 Worst OOF Error Dates:")
print(
    oof_df.nlargest(10, "abs_err")[
        ["date", "weekday", "weather", "temp_c", "humidity_pct", "is_holiday", "actual", "pred", "abs_err"]
    ].to_string(index=False)
)

state["ensemble"] = {
    "full_oof_rmse_int": round(overall_oof, 5),
    "storm_free_oof_rmse_int": round(clean_oof, 5),
    "casual_weights": {n: round(w, 5) for n, w in blend_weights["casual"].items() if w > 0.001},
    "registered_weights": {n: round(w, 5) for n, w in blend_weights["registered"].items() if w > 0.001},
}
save_state(state, STATE_FILE)


# ------------------------------------------------------------------ 7. 7-Seed Final Fit & Integer Submission
tr_full, te_full, nb_cols = add_kernel_weather_neighbors(lab, unl)
feats_full = BASE + nb_cols
smooth_feats_full = SMOOTH_BASE + nb_cols
w_full = sample_weights(tr_full)

final_pred = np.zeros(len(te_full), dtype=float)
for sub_tgt in ("casual", "registered"):
    anchor_col = f"anchor_{sub_tgt}"
    sub_blend = np.zeros(len(te_full), dtype=float)
    for base_name, (build_fn, params, use_smooth, is_res) in best_configs[sub_tgt].items():
        w = blend_weights[sub_tgt][base_name]
        if w <= 1e-4:
            continue
        cols = smooth_feats_full if use_smooth else feats_full
        seed_pred = np.zeros(len(te_full), dtype=float)
        for seed in SEEDS:
            if is_res:
                y_tr = tr_full[sub_tgt].to_numpy(float) - tr_full[anchor_col].to_numpy(float)
                m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_full[cols], y_tr, w_full)
                pred = np.clip(te_full[anchor_col].to_numpy(float) + m.predict(te_full[cols]), 0, None)
            else:
                m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_full[cols], tr_full[sub_tgt], w_full)
                pred = np.clip(m.predict(te_full[cols]), 0, None)
            seed_pred += pred / len(SEEDS)
        sub_blend += w * seed_pred
    final_pred += sub_blend

unl["rentals"] = np.rint(np.clip(final_pred, 0, None)).astype(int)
submission = test[["row_id"]].merge(unl[["row_id", "rentals"]], on="row_id", how="left")
assert submission["rentals"].notna().all() and len(submission) == len(test)
submission["rentals"] = submission["rentals"].astype(int)

oof_tag = int(round(clean_oof))
out_path = f"{PATH_OUT}/submission_v7_oof_{oof_tag}.csv"
submission.to_csv(out_path, index=False)
print(f"\nSaved integer submission to: {out_path}")
print(submission.head())