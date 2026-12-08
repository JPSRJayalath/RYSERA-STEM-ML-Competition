import glob
import json
import os
import warnings

warnings.filterwarnings("ignore")

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

BASE_DIR = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition"
PATH = f"{BASE_DIR}/datasets"
PRED_DIR = f"{BASE_DIR}/predictions"
os.makedirs(PRED_DIR, exist_ok=True)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v2026_16.json")
SEEDS = (
    1616, 42, 101, 2024, 777, 999, 13, 314, 555, 888, 1234, 7, 99, 2025, 333,
    618, 21, 84, 512, 1024, 2026, 73, 199, 409, 821,
)

# Extreme hurricane shutdown days in Washington, DC:
# - 2011-08-27: Hurricane Irene (1,115 rentals; adjacent to test day 2011-08-26)
# - 2012-10-29 & 2012-10-30: Hurricane Sandy (22 & 1,096 rentals; adjacent to test days 2012-10-27 & 2012-11-01)
STORM_DATES = {
    pd.Timestamp("2011-08-27"),
    pd.Timestamp("2012-10-29"),
    pd.Timestamp("2012-10-30"),
}

# Target-tuned GP Kriging observation noise (verified on 25 leak-free CV splits: -19.7 to -28.2 RMSE vs NW)
GP_SIGMA2 = {
    "casual": 0.70,
    "registered": 0.50,
    "rentals": 0.90,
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


# ------------------------------------------------------------------ 1. Forensic Load & Clean (+ Multivariate temp_c Imputation)
train = pd.read_csv(f"{PATH}/train.csv").drop_duplicates().copy()
test = pd.read_csv(f"{PATH}/test.csv").copy()
train.columns = [str(c).strip().lstrip("\ufeff") for c in train.columns]
test.columns = [str(c).strip().lstrip("\ufeff") for c in test.columns]
train["rentals"] = train["casual"] + train["registered"]

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)
full["date"] = pd.to_datetime(full["date"])
for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = pd.to_numeric(full[c], errors="coerce")
for c in ("temp_c", "wind_speed", "feels_like_c"):
    full[c] = full[c].replace(-999, np.nan)
full["humidity_pct"] = full["humidity_pct"].replace(0, np.nan)
full["weather"] = (
    full["weather"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"cleer": "clear"})
)
full = full.sort_values("date").reset_index(drop=True)

# Repair 2012-08-17 feels_like_c=0.0 sensor glitch before fitting imputation
glitch_mask = (
    full["temp_c"].notna()
    & full["feels_like_c"].notna()
    & ((full["feels_like_c"] - full["temp_c"]).abs() > 12.0)
)
full.loc[glitch_mask, "feels_like_c"] = np.nan

# Weather-conditioned humidity imputation first (so humidity_pct is available for multivariate temp_c fit)
weather_medians = full.groupby("weather")["humidity_pct"].median().to_dict()
weather_hum_med = full["weather"].map(weather_medians).astype(float)
hum_interp = full["humidity_pct"].interpolate(limit_direction="both")
missing_h = full["humidity_pct"].isna()
is_rain = full["weather"] == "light_rain_snow"
full.loc[missing_h & is_rain, "humidity_pct"] = weather_hum_med[missing_h & is_rain]
full.loc[missing_h & ~is_rain, "humidity_pct"] = (
    0.70 * weather_hum_med[missing_h & ~is_rain] + 0.30 * hum_interp[missing_h & ~is_rain]
)

# Interpolate wind_speed before multivariate temp_c imputation
full["wind_speed"] = full["wind_speed"].interpolate(limit_direction="both")

# Multivariate temp_c imputation (verified 0.704 C -> 0.587 C RMSE on clean days)
valid_multi = full["temp_c"].notna() & full["feels_like_c"].notna() & full["wind_speed"].notna() & full["humidity_pct"].notna()
def _temp_design(df_sub):
    fl = df_sub["feels_like_c"].to_numpy(float)
    ws = df_sub["wind_speed"].to_numpy(float)
    hm = df_sub["humidity_pct"].to_numpy(float)
    return np.column_stack([np.ones(len(fl)), fl, fl ** 2, ws, hm, fl * ws])

beta_t, *_ = np.linalg.lstsq(_temp_design(full.loc[valid_multi]), full.loc[valid_multi, "temp_c"].to_numpy(float), rcond=None)
missing_t = full["temp_c"].isna() & full["feels_like_c"].notna()
if missing_t.any():
    full.loc[missing_t, "temp_c"] = _temp_design(full.loc[missing_t]) @ beta_t

valid_tf = full["temp_c"].notna() & full["feels_like_c"].notna()
slope_f, int_f = np.polyfit(full.loc[valid_tf, "temp_c"], full.loc[valid_tf, "feels_like_c"], 1)
missing_f = full["feels_like_c"].isna() & full["temp_c"].notna()
if missing_f.any():
    full.loc[missing_f, "feels_like_c"] = slope_f * full.loc[missing_f, "temp_c"] + int_f

for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = full[c].interpolate(limit_direction="both")


# ------------------------------------------------------------------ 2. Feature Engineering (v2026.10 + Verified Calendar Fixes)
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

is_thanksgiving = (full["month"] == 11) & (full["dow"] == 3) & (full["day"] >= 22) & (full["day"] <= 28)
is_black_friday = (full["month"] == 11) & (full["dow"] == 4) & (full["day"] >= 23) & (full["day"] <= 29)
is_xmas_ny = ((full["month"] == 12) & (full["day"] >= 23) & (full["day"] <= 26)) | (
    (full["month"] == 1) & (full["day"] <= 2)
)
full["is_black_friday"] = is_black_friday.astype(float)
full["is_family_holiday"] = (is_thanksgiving | is_xmas_ny).astype(float)
full["is_holiday_mask"] = (is_thanksgiving | is_black_friday | is_xmas_ny).astype(float)
full["is_summer_holiday"] = ((full["is_holiday"] == 1) & (full["temp_c"] >= 20.0)).astype(float)
full["holiday_temp"] = full["is_holiday"] * (full["temp_c"] - 15.0)

full["is_xmas_week"] = (
    ((full["month"] == 12) & (full["day"] >= 23))
    | ((full["month"] == 1) & (full["day"] <= 2))
).astype(float)
full["is_holiday_adj"] = (
    (full["is_holiday"].shift(1).fillna(0) == 1)
    | (full["is_holiday"].shift(-1).fillna(0) == 1)
).astype(float)
full["is_bridge_day"] = (
    (full["is_workingday"] == 1) & (full["is_holiday_adj"] == 1) & ((full["dow"] == 0) | (full["dow"] == 4))
).astype(float)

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
full["wknd_x_ideal"] = (1.0 - full["is_workingday"]) * full["ideal_temp"]

for c in ("temp_c", "wcode", "humidity_pct", "wind_speed"):
    full[f"{c}_prev"] = full[c].shift(1).bfill()
    full[f"{c}_next"] = full[c].shift(-1).ffill()
    full[f"{c}_roll3"] = full[c].rolling(3, center=True, min_periods=1).mean()
    full[f"{c}_roll7"] = full[c].rolling(7, center=True, min_periods=1).mean()
full["temp_change"] = full["temp_c"] - full["temp_c_prev"]
full["temp_vs_roll7"] = full["temp_c"] - full["temp_c_roll7"]
full["hum_change"] = full["humidity_pct"] - full["humidity_pct_prev"]
full["hum_vs_roll7"] = full["humidity_pct"] - full["humidity_pct_roll7"]

BASE = [
    "t", "year", "month", "dow", "is_mon", "is_fri", "is_sat", "is_sun", "is_weekend",
    "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_holiday", "is_black_friday", "is_family_holiday", "is_summer_holiday", "holiday_temp", "is_workingday",
    "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "rain_x_hum", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "temp_change", "temp_vs_roll7", "hum_change", "hum_vs_roll7", "temp_diff", "temp_sq", "temp_hum",
    "ideal_temp", "wknd_x_ideal", "temp_over_28", "feels_over_32", "temp_under_5",
    "hum_over_75", "wind_over_18", "discomfort",
] + [
    f"{c}_{s}"
    for c in ("temp_c", "wcode", "humidity_pct", "wind_speed")
    for s in ("prev", "next", "roll3", "roll7")
]

SMOOTH_BASE = [
    "t", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_mon", "is_fri", "is_sat", "is_sun", "is_holiday", "is_black_friday", "is_family_holiday",
    "is_summer_holiday", "holiday_temp", "is_workingday", "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "rain_x_hum", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "ideal_temp", "wknd_x_ideal", "hum_over_75", "temp_over_28", "feels_over_32", "temp_vs_roll7", "hum_change",
]

GAM_SPLINE_NUM = ["t", "temp_c", "feels_like_c", "humidity_pct", "wind_speed", "temp_vs_roll7"]
GAM_LIN_COLS = [
    "year", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_mon", "is_fri", "is_sat", "is_sun", "is_workingday", "is_holiday",
    "is_black_friday", "is_family_holiday", "is_summer_holiday", "holiday_temp", "is_xmas_week",
    "is_holiday_adj", "is_bridge_day", "wcode", "is_bad_weather", "rain_x_hum",
    "ideal_temp", "wknd_x_ideal", "temp_over_28", "feels_over_32", "hum_over_75", "hum_change",
]


def build_spline_gam():
    pre = ColumnTransformer([
        ("spl", make_pipeline(StandardScaler(), SplineTransformer(n_knots=7, degree=3, include_bias=False)), GAM_SPLINE_NUM),
        ("lin", StandardScaler(), GAM_LIN_COLS),
    ])
    return Pipeline([("pre", pre), ("reg", RidgeCV(alphas=np.logspace(-1, 3.5, 35)))])


def sample_weights(df):
    w = np.ones(len(df), dtype=float)
    w[df["date"].isin(STORM_DATES).to_numpy()] = 0.10
    return w


def fit_with_weights(model, X, y, w):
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


ALL_TARGETS = ("casual", "registered", "rentals")


def _joint_gp_kernel(t1, wd1, dow1, temp1, hum1, wc1, t2, wd2, dow2, temp2, hum2, wc2):
    D = np.abs(t1[:, None] - t2[None, :])
    swd = (wd1[:, None] == wd2[None, :]).astype(float)
    sdow = (dow1[:, None] == dow2[None, :]).astype(float)
    d_yoy = np.abs(D - 364.0)
    yoy = np.where(d_yoy <= 21.0, np.exp(-d_yoy / 5.0), 0.0)
    d_wea = (
        (D / 45.0)
        + np.abs(temp1[:, None] - temp2[None, :]) / 6.0
        + np.abs(hum1[:, None] - hum2[None, :]) / 12.0
        + 1.8 * (wc1[:, None] != wc2[None, :]).astype(float)
        + 1.4 * (1.0 - swd)
    )
    return (
        0.38 * np.exp(-D / 2.0)
        + 0.24 * np.exp(-D / 12.0)
        + 0.14 * swd * np.exp(-D / 10.0)
        + 0.08 * sdow * np.exp(-D / 14.0)
        + 0.08 * yoy
        + 0.35 * np.exp(-d_wea / 1.4)
    )


def add_kriging_weather_neighbors(tr, te, inner_splits=5, inner_seed=1616):
    """
    v2026.16 leak-free feature builder:
    - Exact v2026.10 5-fold inner residualizer + 0.80 Tree4 / 0.12 Sqrt-GAM / 0.08 Log-GAM clean baseline.
    - Adds Exact Closed-Form LOO Joint Time+Weather GP Kriging (gp_add, gp_sq) that de-correlates
      clustered neighbors & combines multi-scale time + workday + DOW + YoY + weather similarity.
    - Preserves all proven v2026.10 Nadaraya-Watson scales alongside GP Kriging.
    """
    tr_out = tr.copy().reset_index(drop=True)
    te_out = te.copy().reset_index(drop=True)

    inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)
    base_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    base_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    gam_log_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    gam_log_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    gam_sq_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    gam_sq_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    w_tr_all = sample_weights(tr_out)
    gam_cols = GAM_SPLINE_NUM + GAM_LIN_COLS
    inner_seeds = (inner_seed, inner_seed + 17)

    for tgt in ALL_TARGETS:
        z_log_all = np.log1p(tr_out[tgt].to_numpy(float))
        z_sq_all = np.sqrt(np.clip(tr_out[tgt].to_numpy(float), 0.0, None))
        for itr, iva in inner_kf.split(tr_out):
            X_itr, y_itr, w_itr = tr_out.iloc[itr][BASE], tr_out.iloc[itr][tgt], w_tr_all[itr]
            X_iva = tr_out.iloc[iva][BASE]

            p_iva_acc = np.zeros(len(iva), dtype=float)
            p_te_acc = np.zeros(len(te_out), dtype=float)
            for s in inner_seeds:
                m_cat = CatBoostRegressor(
                    loss_function="Poisson" if tgt == "casual" else "RMSE",
                    iterations=650, learning_rate=0.03, depth=4, min_data_in_leaf=3,
                    l2_leaf_reg=6.0, random_seed=s, verbose=0,
                ).fit(X_itr, y_itr, sample_weight=w_itr)

                m_lgb = LGBMRegressor(
                    objective="poisson" if tgt == "casual" else "regression",
                    n_estimators=450, learning_rate=0.03, max_depth=4, num_leaves=12,
                    min_child_samples=3, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_lambda=5.0, random_state=s, verbose=-1,
                ).fit(X_itr, y_itr, sample_weight=w_itr)

                xgb_kw = dict(
                    objective="reg:tweedie" if tgt == "casual" else "reg:squarederror",
                    n_estimators=450, learning_rate=0.03, max_depth=4, min_child_weight=2,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                    random_state=s, n_jobs=-1,
                )
                if tgt == "casual":
                    xgb_kw["tweedie_variance_power"] = 1.25
                m_xgb = XGBRegressor(**xgb_kw).fit(X_itr, y_itr, sample_weight=w_itr)

                m_hgb = HistGradientBoostingRegressor(
                    loss="poisson" if tgt == "casual" else "squared_error",
                    max_iter=300, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=3,
                    l2_regularization=3.0, random_state=s,
                ).fit(X_itr, y_itr, sample_weight=w_itr)

                p_iva_acc += (
                    0.35 * np.clip(m_cat.predict(X_iva), 1.0, None)
                    + 0.25 * np.clip(m_lgb.predict(X_iva), 1.0, None)
                    + 0.20 * np.clip(m_xgb.predict(X_iva), 1.0, None)
                    + 0.20 * np.clip(m_hgb.predict(X_iva), 1.0, None)
                ) / len(inner_seeds)
                p_te_acc += (
                    0.35 * np.clip(m_cat.predict(te_out[BASE]), 1.0, None)
                    + 0.25 * np.clip(m_lgb.predict(te_out[BASE]), 1.0, None)
                    + 0.20 * np.clip(m_xgb.predict(te_out[BASE]), 1.0, None)
                    + 0.20 * np.clip(m_hgb.predict(te_out[BASE]), 1.0, None)
                ) / len(inner_seeds)

            base_tr[tgt][iva] = p_iva_acc
            base_te[tgt] += p_te_acc / inner_splits

            m_glog = build_spline_gam()
            m_glog.fit(tr_out.iloc[itr][gam_cols], z_log_all[itr], reg__sample_weight=w_itr)
            gam_log_tr[tgt][iva] = np.clip(np.expm1(np.clip(m_glog.predict(tr_out.iloc[iva][gam_cols]), -1, 10.5)), 1.0, None)
            gam_log_te[tgt] += np.clip(np.expm1(np.clip(m_glog.predict(te_out[gam_cols]), -1, 10.5)), 1.0, None) / inner_splits

            m_gsq = build_spline_gam()
            m_gsq.fit(tr_out.iloc[itr][gam_cols], z_sq_all[itr], reg__sample_weight=w_itr)
            gam_sq_tr[tgt][iva] = np.square(np.clip(m_gsq.predict(tr_out.iloc[iva][gam_cols]), 0.0, None))
            gam_sq_te[tgt] += np.square(np.clip(m_gsq.predict(te_out[gam_cols]), 0.0, None)) / inner_splits

    # Blend 4-tree + GAM into a lower-variance Stage-1 weather baseline before computing residuals
    blend_tr = {
        tgt: np.clip(0.80 * base_tr[tgt] + 0.12 * gam_sq_tr[tgt] + 0.08 * gam_log_tr[tgt], 10.0, None)
        for tgt in ALL_TARGETS
    }
    blend_te = {
        tgt: np.clip(0.80 * base_te[tgt] + 0.12 * gam_sq_te[tgt] + 0.08 * gam_log_te[tgt], 10.0, None)
        for tgt in ALL_TARGETS
    }

    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()
    tr_mask = tr_out["is_holiday_mask"].to_numpy() == 1.0
    gp_basis_mask = (~is_storm) & (~tr_mask)
    basis_idx = np.where(gp_basis_mask)[0]

    tr_t = tr_out["t"].to_numpy(float)
    tr_wd = tr_out["is_workingday"].to_numpy()
    tr_dow = tr_out["dow"].to_numpy()
    tr_temp = tr_out["temp_c"].to_numpy(float)
    tr_hum = tr_out["humidity_pct"].to_numpy(float)
    tr_wcode = tr_out["wcode"].to_numpy(float)

    # Precompute clean-basis GP kernel matrix once across all targets
    K_bb = _joint_gp_kernel(
        tr_t[basis_idx], tr_wd[basis_idx], tr_dow[basis_idx],
        tr_temp[basis_idx], tr_hum[basis_idx], tr_wcode[basis_idx],
        tr_t[basis_idx], tr_wd[basis_idx], tr_dow[basis_idx],
        tr_temp[basis_idx], tr_hum[basis_idx], tr_wcode[basis_idx],
    )
    K_inv_by_tgt = {}
    K_inv_diag_by_tgt = {}
    for tgt in ALL_TARGETS:
        K_reg = K_bb + GP_SIGMA2[tgt] * np.eye(len(basis_idx))
        K_inv = np.linalg.inv(K_reg)
        K_inv_by_tgt[tgt] = K_inv
        K_inv_diag_by_tgt[tgt] = np.clip(np.diag(K_inv), 1e-8, None)

    def _weighted_avg(W, vals):
        W_sum = W.sum(axis=1)
        return np.divide(W @ vals, W_sum, out=np.full(W.shape[0], np.nan), where=W_sum > 1e-12)

    def _compute(df, df_base, df_blend, df_glog, df_gsq, exclude_self):
        feats = {}
        df_t = df["t"].to_numpy(float)
        df_wd = df["is_workingday"].to_numpy()
        df_dow = df["dow"].to_numpy()
        df_temp = df["temp_c"].to_numpy(float)
        df_hum = df["humidity_pct"].to_numpy(float)
        df_wc = df["wcode"].to_numpy(float)
        df_fam = df["is_holiday_mask"].to_numpy() == 1.0

        d = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d[d == 0] = np.inf
        d[:, is_storm] = np.inf
        d[:, tr_mask] = np.inf

        same_wd = df_wd[:, None] == tr_wd[None, :]
        same_dow = df_dow[:, None] == tr_dow[None, :]
        d_wd = np.where(same_wd, d, np.inf)
        d_dow = np.where(same_dow, d, np.inf)

        d_temp = np.abs(df_temp[:, None] - tr_temp[None, :])
        d_hum = np.abs(df_hum[:, None] - tr_hum[None, :])
        d_wc = (df_wc[:, None] != tr_wcode[None, :]).astype(float)
        d_wea = (d / 45.0) + (d_temp / 6.0) + (d_hum / 12.0) + 1.8 * d_wc + 1.4 * (~same_wd).astype(float)
        d_wea[d == np.inf] = np.inf

        d_raw = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d_raw[d_raw == 0] = np.inf
        d_raw[:, is_storm] = np.inf
        d_yoy = np.abs(d_raw - 364.0)
        d_yoy = np.where(np.isfinite(d_raw) & (d_yoy <= 21.0), d_yoy, np.inf)

        # Cross-kernel from df to clean GP basis
        K_db = _joint_gp_kernel(
            df_t, df_wd, df_dow, df_temp, df_hum, df_wc,
            tr_t[basis_idx], tr_wd[basis_idx], tr_dow[basis_idx],
            tr_temp[basis_idx], tr_hum[basis_idx], tr_wcode[basis_idx],
        )

        cols_by_tgt = {tgt: [] for tgt in ALL_TARGETS}
        for tgt in ALL_TARGETS:
            yr = tr_out[tgt].to_numpy(float)
            b_tr = df_blend_tr = blend_tr[tgt]
            b_df = df_blend[tgt]

            res_clip = 2200.0 if tgt == "rentals" else 1800.0
            res_add = np.clip(yr - b_tr, -res_clip, res_clip)
            res_mul = np.clip(yr / b_tr, 0.45, 1.85)
            res_sq = np.clip(np.sqrt(np.clip(yr, 0.0, None)) - np.sqrt(b_tr), -30.0, 30.0)

            def _add(col_name, arr):
                feats[col_name] = arr
                cols_by_tgt[tgt].append(col_name)

            _add(f"base_oof_{tgt}", df_base[tgt])
            _add(f"gam_log_{tgt}", df_glog[tgt])
            _add(f"gam_sqrt_{tgt}", df_gsq[tgt])

            # Exact Closed-Form LOO / Kriging Joint Time+Weather GP (Additive & Sqrt Space)
            K_inv = K_inv_by_tgt[tgt]
            K_diag = K_inv_diag_by_tgt[tgt]
            r_add_b = res_add[basis_idx]
            r_sq_b = res_sq[basis_idx]
            alpha_add = K_inv @ r_add_b
            alpha_sq = K_inv @ r_sq_b

            if exclude_self:
                gp_r_add = np.zeros(len(df), dtype=float)
                gp_r_sq = np.zeros(len(df), dtype=float)
                # Exact LOO for basis rows
                gp_r_add[basis_idx] = r_add_b - alpha_add / K_diag
                gp_r_sq[basis_idx] = r_sq_b - alpha_sq / K_diag
                # Standard Kriging for non-basis rows (storms/family holidays in train)
                non_basis = np.where(~gp_basis_mask)[0]
                if len(non_basis) > 0:
                    gp_r_add[non_basis] = K_db[non_basis] @ alpha_add
                    gp_r_sq[non_basis] = K_db[non_basis] @ alpha_sq
            else:
                gp_r_add = K_db @ alpha_add
                gp_r_sq = K_db @ alpha_sq

            gp_pred_sq = np.square(np.clip(np.sqrt(b_df) + gp_r_sq, 0.0, None))
            gp_pred_add = np.where(df_fam, gp_pred_sq, np.clip(b_df + gp_r_add, 0.0, None))
            _add(f"gp_add_{tgt}", gp_pred_add)
            _add(f"gp_sq_{tgt}", gp_pred_sq)

            # Proven v2026.10 Nadaraya-Watson multi-scale kernels
            for tag, dist, taus in [
                ("all", d, (1.5, 4.5, 14.0)),
                ("wd", d_wd, (5.0, 18.0)),
                ("dow", d_dow, (7.0, 14.0)),
            ]:
                for tau in taus:
                    W = np.where(np.isfinite(dist), np.exp(-dist / tau), 0.0)
                    avg_add = np.nan_to_num(_weighted_avg(W, res_add), nan=0.0)
                    avg_mul = np.nan_to_num(_weighted_avg(W, res_mul), nan=1.0)
                    add_pred = np.where(df_fam, b_df * avg_mul, b_df + avg_add)
                    _add(f"kadd_{tgt}_{tag}_{tau}", add_pred)
                    _add(f"kmul_{tgt}_{tag}_{tau}", b_df * avg_mul)

            W_wea = np.where(np.isfinite(d_wea), np.exp(-d_wea / 1.2), 0.0)
            _add(f"kwea_mul_{tgt}", b_df * np.nan_to_num(_weighted_avg(W_wea, res_mul), nan=1.0))

            W_yoy = np.where(np.isfinite(d_yoy), np.exp(-d_yoy / 5.0), 0.0)
            _add(f"kyoy_mul_{tgt}", b_df * np.nan_to_num(_weighted_avg(W_yoy, res_mul), nan=1.0))

            order_wd = np.argsort(d_wd, axis=1)[:, :5]
            valid_wd = np.isfinite(np.take_along_axis(d_wd, order_wd, axis=1))
            med_res = np.nanmedian(np.where(valid_wd, res_add[order_wd], np.nan), axis=1)
            med_pred = np.where(df_fam, b_df, b_df + np.nan_to_num(med_res, nan=0.0))
            _add(f"med_wd5_{tgt}", med_pred)

            # Upgraded anchor combining GP Kriging + proven NW kernels
            feats[f"anchor_{tgt}"] = (
                0.35 * feats[f"gp_add_{tgt}"]
                + 0.25 * feats[f"gp_sq_{tgt}"]
                + 0.15 * feats[f"kadd_{tgt}_all_4.5"]
                + 0.15 * feats[f"kmul_{tgt}_all_4.5"]
                + 0.10 * feats[f"med_wd5_{tgt}"]
            )

        return pd.DataFrame(feats, index=df.index), cols_by_tgt

    tr_nb, cols_by_tgt = _compute(tr_out, base_tr, blend_tr, gam_log_tr, gam_sq_tr, exclude_self=True)
    te_nb, _ = _compute(te_out, base_te, blend_te, gam_log_te, gam_sq_te, exclude_self=False)
    return pd.concat([tr_out, tr_nb], axis=1), pd.concat([te_out, te_nb], axis=1), cols_by_tgt


# ------------------------------------------------------------------ 3. Precompute CV Folds (Exact Winning 5x10 = 50 folds)
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=1616)

folds = []
for tr_idx, va_idx in rkf.split(lab):
    tr_f, va_f, cols_by_tgt = add_kriging_weather_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx], inner_splits=5)
    folds.append((tr_f, va_f, cols_by_tgt))

print(
    f"Precomputed {len(folds)} leak-free v2026.16 CV folds "
    "(Joint Time+Weather GP Kriging + Multivariate Imputation + Calendar Fix + v2026.10 Engine).\n",
    flush=True,
)


def get_cols(cols_by_tgt, sub_tgt, use_smooth):
    nb = cols_by_tgt[sub_tgt]
    return (SMOOTH_BASE + nb) if use_smooth else (BASE + nb)


def eval_subtarget_cv(build_fn, sub_tgt, use_smooth=False, is_residual=False, drop_storms_fit=False, return_oof=False):
    rmses, oof_list = [], []
    anchor_col = f"anchor_{sub_tgt}"
    for tr_f, va_f, cols_by_tgt in folds:
        cols = get_cols(cols_by_tgt, sub_tgt, use_smooth)
        if drop_storms_fit:
            tr_use = tr_f[~tr_f["date"].isin(STORM_DATES)].reset_index(drop=True)
            w = np.ones(len(tr_use), dtype=float)
        else:
            tr_use = tr_f
            w = sample_weights(tr_use)

        if is_residual:
            y_tr = tr_use[sub_tgt].to_numpy(float) - tr_use[anchor_col].to_numpy(float)
            m = fit_with_weights(build_fn(sub_tgt, 42), tr_use[cols], y_tr, w)
            pred = np.clip(va_f[anchor_col].to_numpy(float) + m.predict(va_f[cols]), 0, None)
        else:
            m = fit_with_weights(build_fn(sub_tgt, 42), tr_use[cols], tr_use[sub_tgt], w)
            pred = np.clip(m.predict(va_f[cols]), 0, None)

        clean_va = ~va_f["date"].isin(STORM_DATES).to_numpy()
        rmses.append(root_mean_squared_error(va_f[sub_tgt].to_numpy()[clean_va], pred[clean_va]))
        oof_list.append(pred)
    if return_oof:
        return float(np.mean(rmses)), np.concatenate(oof_list)
    return float(np.mean(rmses))


# ------------------------------------------------------------------ 4. Model Builders (Exact Proven v2026.10 Winners)
def build_cat(params, sub_tgt, seed=42, is_residual=False):
    loss = "RMSE" if is_residual else ("Poisson" if sub_tgt == "casual" else "RMSE")
    p = {**params, "loss_function": loss, "random_seed": seed, "verbose": 0}
    return CatBoostRegressor(**p)


def build_cat_sqrt(params, sub_tgt, seed=42):
    p = {**params, "loss_function": "RMSE", "random_seed": seed, "verbose": 0}
    return TransformedTargetRegressor(
        regressor=CatBoostRegressor(**p), func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False
    )


def build_lgb(params, sub_tgt, seed=42, is_residual=False):
    obj = "regression" if is_residual else ("poisson" if sub_tgt == "casual" else "regression")
    p = {**params, "objective": obj, "subsample_freq": 1, "random_state": seed, "verbose": -1}
    return LGBMRegressor(**p)


def build_lgb_sqrt(params, sub_tgt, seed=42):
    p = {**params, "objective": "regression", "subsample_freq": 1, "random_state": seed, "verbose": -1}
    return TransformedTargetRegressor(
        regressor=LGBMRegressor(**p), func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False
    )


def build_xgb(params, sub_tgt, seed=42, is_residual=False):
    obj = "reg:squarederror" if is_residual else ("reg:tweedie" if sub_tgt == "casual" else "reg:squarederror")
    p = {**params, "objective": obj, "random_state": seed, "n_jobs": -1}
    if obj != "reg:tweedie":
        p.pop("tweedie_variance_power", None)
    return XGBRegressor(**p)


def build_xgb_sqrt(params, sub_tgt, seed=42):
    p = {**params, "objective": "reg:squarederror", "random_state": seed, "n_jobs": -1}
    p.pop("tweedie_variance_power", None)
    return TransformedTargetRegressor(
        regressor=XGBRegressor(**p), func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False
    )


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


def build_krr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
        ),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )


def build_svr(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        SVR(C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
    )


def build_svr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )


def build_svr_log(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_log1p_pos, inverse_func=_expm1_pos, check_inverse=False,
    )


def build_mlp(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(params["h1"], params["h2"]),
            activation="relu",
            alpha=params["alpha"],
            learning_rate_init=params["lr"],
            max_iter=700,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=seed,
        ),
    )


def build_gp(params, sub_tgt, seed=42):
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e3)) * RBF(length_scale=5.0, length_scale_bounds=(0.3, 150.0))
        + ConstantKernel(0.5, (1e-2, 1e3)) * Matern(length_scale=5.0, length_scale_bounds=(0.3, 150.0), nu=1.5)
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 20.0))
    )
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=seed),
    )


# ------------------------------------------------------------------ 5. Optuna Tuners
def tune_cat(trial, sub_tgt, mode="raw"):
    params = {
        "iterations": trial.suggest_int("iterations", 400, 1400),
        "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.065, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 2, 15),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_cat_sqrt(params, t, s), sub_tgt)
    return eval_subtarget_cv(lambda t, s: build_cat(params, t, s, mode == "residual"), sub_tgt, is_residual=(mode == "residual"))


def tune_lgb(trial, sub_tgt, mode="raw"):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.07, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "num_leaves": trial.suggest_int("num_leaves", 6, 28),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 18),
        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_lgb_sqrt(params, t, s), sub_tgt)
    return eval_subtarget_cv(lambda t, s: build_lgb(params, t, s, mode == "residual"), sub_tgt, is_residual=(mode == "residual"))


def tune_xgb(trial, sub_tgt, mode="raw"):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.07, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 14),
        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_xgb_sqrt(params, t, s), sub_tgt)
    if sub_tgt == "casual" and mode == "raw":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.6)
    return eval_subtarget_cv(lambda t, s: build_xgb(params, t, s, mode == "residual"), sub_tgt, is_residual=(mode == "residual"))


def tune_spline(trial, sub_tgt):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 10),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 1.0, 2000.0, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_spline(params, t, s), sub_tgt, use_smooth=True)


def tune_krr(trial, sub_tgt, is_residual=False):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_krr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual)


def tune_krr_sqrt(trial, sub_tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_krr_sqrt(params, t, s), sub_tgt, use_smooth=True)


def tune_svr(trial, sub_tgt, is_residual=False):
    c_hi = 18000.0 if not is_residual else 4000.0
    eps_hi = 100.0 if not is_residual else 60.0
    params = {
        "C": trial.suggest_float("C", 40.0, c_hi, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.5, eps_hi, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual)


def tune_svr_sqrt(trial, sub_tgt):
    params = {
        "C": trial.suggest_float("C", 2.0, 400.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.05, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr_sqrt(params, t, s), sub_tgt, use_smooth=True)


def tune_svr_log(trial, sub_tgt):
    params = {
        "C": trial.suggest_float("C", 0.5, 80.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.01, 0.4, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr_log(params, t, s), sub_tgt, use_smooth=True)


def tune_mlp_res(trial, sub_tgt):
    params = {
        "h1": trial.suggest_int("h1", 32, 96, step=32),
        "h2": trial.suggest_int("h2", 16, 48, step=16),
        "alpha": trial.suggest_float("alpha", 0.5, 30.0, log=True),
        "lr": trial.suggest_float("lr", 1e-3, 8e-3, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_mlp(params, t, s), sub_tgt, use_smooth=True, is_residual=True, drop_storms_fit=True
    )


# ------------------------------------------------------------------ 6. Exact Pruned v2026.10 Winner Roster (Zero Weak Models)
TARGET_TUNERS = {
    "casual": [
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True,  True,  False, 38),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True,  True,  False, 36),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 38),
        ("SVR_LOG",  tune_svr_log,  build_svr_log,  True,  False, False, 34),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 36),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 36),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 34),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 34),
        ("MLP_RES",  tune_mlp_res,  build_mlp,      True,  True,  True,  30),
    ],
    "registered": [
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 38),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 38),
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True,  True,  False, 36),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True,  True,  False, 36),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 36),
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 36),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 34),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 34),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 34),
        ("XGB",      tune_xgb,      build_xgb,      False, False, False, 34),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 34),
    ],
    "rentals": [
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 38),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 38),
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True,  True,  False, 36),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True,  True,  False, 36),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 36),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 36),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, False, 32),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 32),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 32),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 32),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 32),
    ],
}

AUTO_MODELS_BY_TGT = {
    "casual": [("GP", build_gp, True, False, True)],
    "registered": [],
    "rentals": [("GP", build_gp, True, False, True)],
}


def optimize_blend_weights(oof_dict, y_true, mask, l2_penalty=22.0):
    names = list(oof_dict.keys())
    P = np.column_stack([oof_dict[n][mask] for n in names])
    y_m = y_true[mask]

    def loss(w):
        w = np.clip(w, 0.0, None)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        return root_mean_squared_error(y_m, P @ w) + l2_penalty * np.sum(w ** 2)

    w0 = np.ones(len(names)) / len(names)
    res = minimize(
        loss, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.clip(res.x, 0.0, None)
    w_opt = w_opt / w_opt.sum()
    return dict(zip(names, w_opt))


dates_oof = np.concatenate([va_f["date"].to_numpy() for _, va_f, _ in folds])
is_clean_oof = ~pd.Series(dates_oof).isin(STORM_DATES).to_numpy()

state = load_saved_state(STATE_FILE)
best_configs = {tgt: {} for tgt in ALL_TARGETS}
oof_preds = {tgt: {} for tgt in ALL_TARGETS}
blend_weights = {}
oof_blends = {}

for sub_tgt in ALL_TARGETS:
    print(f"================ TUNING TARGET: {sub_tgt.upper()} ================", flush=True)
    for base_name, tune_fn, build_fn, use_smooth, is_res, drop_s, n_trials in TARGET_TUNERS[sub_tgt]:
        key = f"{base_name}_{sub_tgt}"
        prev_entry = state["models"].get(key)
        prev_params = prev_entry.get("best_params") if prev_entry else None
        prev_rmse = prev_entry.get("best_cv_rmse", float("inf")) if prev_entry else float("inf")

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1616))
        if prev_params:
            study.enqueue_trial(prev_params)

        study.optimize(
            lambda trial: tune_fn(trial, sub_tgt),
            n_trials=n_trials,
            show_progress_bar=False,
            catch=(ValueError, FloatingPointError, np.linalg.LinAlgError),
        )

        if not any(t.value is not None for t in study.trials):
            print(f"[WARN] {key} produced no valid trials. Skipping.", flush=True)
            continue

        chosen_params = study.best_params if (prev_params is None or study.best_value <= prev_rmse) else prev_params
        cv_mean, oof_vec = eval_subtarget_cv(
            lambda t, s: build_fn(chosen_params, t, s),
            sub_tgt, use_smooth=use_smooth, is_residual=is_res, drop_storms_fit=drop_s, return_oof=True,
        )

        best_configs[sub_tgt][base_name] = (build_fn, chosen_params, use_smooth, is_res, drop_s)
        oof_preds[sub_tgt][base_name] = oof_vec
        state["models"][key] = {"best_cv_rmse": round(cv_mean, 5), "best_params": chosen_params}
        save_state(state, STATE_FILE)
        print(f"  {key:22s} | Storm-Free CV RMSE: {cv_mean:.2f}", flush=True)

    for base_name, build_fn, use_smooth, is_res, drop_s in AUTO_MODELS_BY_TGT[sub_tgt]:
        key = f"{base_name}_{sub_tgt}"
        cv_m, oof_v = eval_subtarget_cv(
            lambda t, s: build_fn({}, t, s),
            sub_tgt, use_smooth=use_smooth, is_residual=is_res, drop_storms_fit=drop_s, return_oof=True,
        )
        best_configs[sub_tgt][base_name] = (build_fn, {}, use_smooth, is_res, drop_s)
        oof_preds[sub_tgt][base_name] = oof_v
        state["models"][key] = {"best_cv_rmse": round(cv_m, 5), "best_params": {}}
        save_state(state, STATE_FILE)
        print(f"  {key:22s} | Storm-Free CV RMSE: {cv_m:.2f} (Auto)", flush=True)

    y_sub = np.concatenate([va_f[sub_tgt].to_numpy() for _, va_f, _ in folds])
    w_sub = optimize_blend_weights(oof_preds[sub_tgt], y_sub, is_clean_oof, l2_penalty=22.0)
    blend_weights[sub_tgt] = w_sub
    oof_blends[sub_tgt] = sum(w_sub[n] * oof_preds[sub_tgt][n] for n in w_sub)
    sub_clean_rmse = root_mean_squared_error(y_sub[is_clean_oof], oof_blends[sub_tgt][is_clean_oof])
    print(f"--> {sub_tgt.upper()} Storm-Free Blend OOF RMSE: {sub_clean_rmse:.2f}", flush=True)
    for n, w in sorted(w_sub.items(), key=lambda x: -x[1]):
        if w > 0.01:
            print(f"    {n:10s}: {w:.3f}")
    print()

y_total_oof = np.concatenate([va_f["rentals"].to_numpy() for _, va_f, _ in folds])
oof_split_sum = oof_blends["casual"] + oof_blends["registered"]
oof_direct = oof_blends["rentals"]

split_clean_oof = root_mean_squared_error(y_total_oof[is_clean_oof], np.rint(np.clip(oof_split_sum[is_clean_oof], 0, None)))
direct_clean_oof = root_mean_squared_error(y_total_oof[is_clean_oof], np.rint(np.clip(oof_direct[is_clean_oof], 0, None)))

res_alpha = minimize_scalar(
    lambda a: root_mean_squared_error(y_total_oof[is_clean_oof], a * oof_split_sum[is_clean_oof] + (1.0 - a) * oof_direct[is_clean_oof]),
    bounds=(0.40, 1.0),
    method="bounded",
)
alpha_split = float(res_alpha.x)
total_oof_pred = alpha_split * oof_split_sum + (1.0 - alpha_split) * oof_direct
total_oof_int = np.rint(np.clip(total_oof_pred, 0, None))
overall_oof = root_mean_squared_error(y_total_oof, total_oof_int)
clean_oof = root_mean_squared_error(y_total_oof[is_clean_oof], total_oof_int[is_clean_oof])

print("========================================================")
print(f"Path A (casual + registered) Storm-Free OOF : {split_clean_oof:.2f}")
print(f"Path B (direct rentals)      Storm-Free OOF : {direct_clean_oof:.2f}")
print(f"Optimal Dual-Path alpha (split weight)      : {alpha_split:.3f}")
print(f"v2026.16 Full OOF RMSE (incl. storms)       : {overall_oof:.2f}")
print(f"v2026.16 Storm-Free OOF RMSE (GP Kriging)   : {clean_oof:.2f}")
print("========================================================")

state["ensemble"] = {
    "full_oof_rmse_int": round(overall_oof, 5),
    "storm_free_oof_rmse_int": round(clean_oof, 5),
    "split_oof_rmse_int": round(split_clean_oof, 5),
    "direct_oof_rmse_int": round(direct_clean_oof, 5),
    "alpha_split": round(alpha_split, 5),
    "casual_weights": {n: round(w, 5) for n, w in blend_weights["casual"].items() if w > 0.001},
    "registered_weights": {n: round(w, 5) for n, w in blend_weights["registered"].items() if w > 0.001},
    "rentals_weights": {n: round(w, 5) for n, w in blend_weights["rentals"].items() if w > 0.001},
}
save_state(state, STATE_FILE)


# ------------------------------------------------------------------ 7. 3x Inner-Shuffle Averaged Features + 25-Seed Full + 100-Bag Hybrid
tr_list, te_list = [], []
for s_in in (1616, 2026, 7777):
    tr_s, te_s, cols_by_tgt_full = add_kriging_weather_neighbors(lab, unl, inner_splits=5, inner_seed=s_in)
    tr_list.append(tr_s)
    te_list.append(te_s)

tr_full = tr_list[0].copy()
te_full = te_list[0].copy()
nb_all_cols = sorted(
    {c for tgt in ALL_TARGETS for c in cols_by_tgt_full[tgt]}
    | {f"anchor_{t}" for t in ALL_TARGETS}
)
for c in nb_all_cols:
    tr_full[c] = sum(d[c].to_numpy(float) for d in tr_list) / len(tr_list)
    te_full[c] = sum(d[c].to_numpy(float) for d in te_list) / len(te_list)

w_full = sample_weights(tr_full)
tr_full_clean = tr_full[~tr_full["date"].isin(STORM_DATES)].reset_index(drop=True)

full_by_tgt, bag_by_tgt = {}, {}
for sub_tgt in ALL_TARGETS:
    anchor_col = f"anchor_{sub_tgt}"
    sub_full_blend = np.zeros(len(te_full), dtype=float)
    sub_fold_blend = np.zeros(len(te_full), dtype=float)

    for base_name, (build_fn, params, use_smooth, is_res, drop_s) in best_configs[sub_tgt].items():
        w = blend_weights[sub_tgt][base_name]
        if w <= 1e-4:
            continue
        cols = get_cols(cols_by_tgt_full, sub_tgt, use_smooth)
        tr_use = tr_full_clean if drop_s else tr_full
        w_use = np.ones(len(tr_use), dtype=float) if drop_s else w_full

        seed_pred = np.zeros(len(te_full), dtype=float)
        for seed in SEEDS:
            if is_res:
                y_tr = tr_use[sub_tgt].to_numpy(float) - tr_use[anchor_col].to_numpy(float)
                m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_use[cols], y_tr, w_use)
                pred = np.clip(te_full[anchor_col].to_numpy(float) + m.predict(te_full[cols]), 0, None)
            else:
                m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_use[cols], tr_use[sub_tgt], w_use)
                pred = np.clip(m.predict(te_full[cols]), 0, None)
            seed_pred += pred / len(SEEDS)
        sub_full_blend += w * seed_pred

        bag_kf = RepeatedKFold(n_splits=10, n_repeats=10, random_state=1616)
        n_bags = 100
        bag_p = np.zeros(len(te_full), dtype=float)
        for fold_i, (b_idx, _) in enumerate(bag_kf.split(tr_use)):
            tr_b = tr_use.iloc[b_idx]
            w_b = w_use[b_idx]
            if is_res:
                y_b = tr_b[sub_tgt].to_numpy(float) - tr_b[anchor_col].to_numpy(float)
                mb = fit_with_weights(build_fn(params, sub_tgt, 100 + fold_i), tr_b[cols], y_b, w_b)
                pb = np.clip(te_full[anchor_col].to_numpy(float) + mb.predict(te_full[cols]), 0, None)
            else:
                mb = fit_with_weights(build_fn(params, sub_tgt, 100 + fold_i), tr_b[cols], tr_b[sub_tgt], w_b)
                pb = np.clip(mb.predict(te_full[cols]), 0, None)
            bag_p += pb / float(n_bags)
        sub_fold_blend += w * bag_p

    full_by_tgt[sub_tgt] = sub_full_blend
    bag_by_tgt[sub_tgt] = sub_fold_blend

oof_tag = int(round(clean_oof))


def _save_sub(w_full_ratio, fname):
    p_tgt = {t: w_full_ratio * full_by_tgt[t] + (1.0 - w_full_ratio) * bag_by_tgt[t] for t in ALL_TARGETS}
    raw_final = alpha_split * (p_tgt["casual"] + p_tgt["registered"]) + (1.0 - alpha_split) * p_tgt["rentals"]
    tmp = unl[["row_id"]].copy()
    tmp["rentals"] = np.rint(np.clip(raw_final, 0, None)).astype(int)
    sub = test[["row_id"]].merge(tmp, on="row_id", how="left")
    assert sub["rentals"].notna().all() and len(sub) == len(test)
    sub["rentals"] = sub["rentals"].astype(int)
    out_p = f"{PRED_DIR}/{fname}"
    sub.to_csv(out_p, index=False)
    print(f"Saved {fname} -> {out_p}")
    return sub


sub_65 = _save_sub(0.65, f"submission_v2026_16_krig_65_35_oof_{oof_tag}.csv")
sub_75 = _save_sub(0.75, f"submission_v2026_16_krig_75_25_oof_{oof_tag}.csv")
print(sub_75.head())

# Orthogonal Champion Blend with v2026.10 (396.72377)
v10_cands = glob.glob(f"{PRED_DIR}/submission_v2026_10_oof_*.csv") + glob.glob(f"{PATH}/submission_v2026_10_oof_*.csv")
if v10_cands:
    p_v10 = max(v10_cands, key=os.path.getmtime)
    v10_vals = pd.read_csv(p_v10).set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
    v16_vals = sub_75.set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
    champ = pd.DataFrame({
        "row_id": test["row_id"].to_numpy(),
        "rentals": np.rint(np.clip(0.55 * v16_vals + 0.45 * v10_vals, 0, None)).astype(int),
    })
    pchamp = f"{PRED_DIR}/submission_v2026_16_plus_v2026_10.csv"
    champ.to_csv(pchamp, index=False)
    print(f"Saved champion blend (55% v2026.16 + 45% v2026.10 [396.72]) -> {pchamp} (MAD={np.mean(np.abs(v16_vals - v10_vals)):.1f})")