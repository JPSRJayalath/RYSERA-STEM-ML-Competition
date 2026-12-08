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
from sklearn.linear_model import BayesianRidge, HuberRegressor, Ridge, RidgeCV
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
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v2026_3.json")
SEEDS = (42, 101, 2024, 777, 999, 13, 314, 555, 888, 1234, 7, 99, 2025, 333, 618)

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


# ------------------------------------------------------------------ 1. Forensic Load & Clean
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

# Repair 2012-08-17 feels_like_c=0.0 sensor glitch before fitting linear imputation
glitch_mask = (
    full["temp_c"].notna()
    & full["feels_like_c"].notna()
    & ((full["feels_like_c"] - full["temp_c"]).abs() > 12.0)
)
full.loc[glitch_mask, "feels_like_c"] = np.nan

valid_tf = full["temp_c"].notna() & full["feels_like_c"].notna()
slope_t, int_t = np.polyfit(full.loc[valid_tf, "feels_like_c"], full.loc[valid_tf, "temp_c"], 1)
slope_f, int_f = np.polyfit(full.loc[valid_tf, "temp_c"], full.loc[valid_tf, "feels_like_c"], 1)

missing_t = full["temp_c"].isna() & full["feels_like_c"].notna()
full.loc[missing_t, "temp_c"] = slope_t * full.loc[missing_t, "feels_like_c"] + int_t

missing_f = full["feels_like_c"].isna() & full["temp_c"].notna()
full.loc[missing_f, "feels_like_c"] = slope_f * full.loc[missing_f, "temp_c"] + int_f

# Weather-conditioned humidity imputation (pandas-3 safe)
weather_medians = full.groupby("weather")["humidity_pct"].median().to_dict()
weather_hum_med = full["weather"].map(weather_medians).astype(float)
hum_interp = full["humidity_pct"].interpolate(limit_direction="both")
missing_h = full["humidity_pct"].isna()
is_rain = full["weather"] == "light_rain_snow"
full.loc[missing_h & is_rain, "humidity_pct"] = weather_hum_med[missing_h & is_rain]
full.loc[missing_h & ~is_rain, "humidity_pct"] = (
    0.70 * weather_hum_med[missing_h & ~is_rain] + 0.30 * hum_interp[missing_h & ~is_rain]
)

for c in ("temp_c", "feels_like_c", "humidity_pct", "wind_speed"):
    full[c] = full[c].interpolate(limit_direction="both")


# ------------------------------------------------------------------ 2. Feature Engineering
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
is_xmas_ny = ((full["month"] == 12) & (full["day"] >= 24) & (full["day"] <= 26)) | (
    (full["month"] == 1) & (full["day"] <= 2)
)
full["is_family_holiday"] = (is_thanksgiving | is_xmas_ny).astype(float)
full["is_summer_holiday"] = ((full["is_holiday"] == 1) & (full["temp_c"] >= 20.0)).astype(float)
full["holiday_temp"] = full["is_holiday"] * (full["temp_c"] - 15.0)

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
    "is_holiday", "is_family_holiday", "is_summer_holiday", "holiday_temp", "is_workingday",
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
    "is_mon", "is_fri", "is_sat", "is_sun", "is_holiday", "is_family_holiday",
    "is_summer_holiday", "holiday_temp", "is_workingday", "is_xmas_week", "is_holiday_adj", "is_bridge_day",
    "wcode", "is_bad_weather", "rain_x_hum", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
    "ideal_temp", "wknd_x_ideal", "hum_over_75", "temp_over_28", "feels_over_32", "temp_vs_roll7", "hum_change",
]

GAM_SPLINE_NUM = ["t", "temp_c", "feels_like_c", "humidity_pct", "wind_speed", "temp_vs_roll7"]
GAM_LIN_COLS = [
    "year", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow_sin", "dow_cos",
    "is_mon", "is_fri", "is_sat", "is_sun", "is_workingday", "is_holiday",
    "is_family_holiday", "is_summer_holiday", "holiday_temp", "is_xmas_week",
    "is_holiday_adj", "is_bridge_day", "wcode", "is_bad_weather", "rain_x_hum",
    "ideal_temp", "wknd_x_ideal", "temp_over_28", "feels_over_32", "hum_over_75", "hum_change",
]


def spline_gam():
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


def _joint_gp_kernel(df_a, df_b):
    """
    Joint temporal + 7-day periodic + workday + weather covariance kernel.
    Solves all neighbor interactions simultaneously via matrix inversion
    (eliminating double-counting when both t-1 and t+1 exist).
    """
    ta = df_a["t"].to_numpy(float)[:, None]
    tb = df_b["t"].to_numpy(float)[None, :]
    d = np.abs(ta - tb)

    # Matern(nu=1.5) short-range + medium-range time continuity
    r_short = np.sqrt(3.0) * d / 2.5
    k_short = (1.0 + r_short) * np.exp(-r_short)

    r_med = np.sqrt(3.0) * d / 12.0
    k_med = (1.0 + r_med) * np.exp(-r_med)

    # Locally-periodic 7-day weekly kernel (captures strong lag +/- 7 correlation)
    k_per7 = np.exp(-2.0 * np.sin(np.pi * d / 7.0) ** 2 / (0.55 ** 2)) * np.exp(-d / 28.0)

    # Same-workday time continuity
    same_wd = (df_a["is_workingday"].to_numpy()[:, None] == df_b["is_workingday"].to_numpy()[None, :]).astype(float)
    k_wd = same_wd * np.exp(-d / 7.0)

    # Weather + calendar similarity kernel
    d_temp = np.abs(df_a["temp_c"].to_numpy(float)[:, None] - df_b["temp_c"].to_numpy(float)[None, :])
    d_hum = np.abs(df_a["humidity_pct"].to_numpy(float)[:, None] - df_b["humidity_pct"].to_numpy(float)[None, :])
    d_wc = (df_a["wcode"].to_numpy(float)[:, None] != df_b["wcode"].to_numpy(float)[None, :]).astype(float)
    d_wea = (d / 45.0) + (d_temp / 6.0) + (d_hum / 12.0) + 1.8 * d_wc + 1.4 * (1.0 - same_wd)
    k_wea = np.exp(-d_wea / 1.3)

    return 0.36 * k_short + 0.18 * k_med + 0.16 * k_per7 + 0.15 * k_wd + 0.15 * k_wea

def build_spline_gam():
    pre = ColumnTransformer([
        ("spl", make_pipeline(StandardScaler(), SplineTransformer(n_knots=7, degree=3, include_bias=False)), GAM_SPLINE_NUM),
        ("lin", StandardScaler(), GAM_LIN_COLS),
    ])
    return Pipeline([("pre", pre), ("reg", RidgeCV(alphas=np.logspace(-1, 3.5, 35)))])


def _gp_smooth_residuals(K_clean, K_tr_clean, K_te_clean, clean_idx, y_res_clean, lam):
    """
    Exact leak-free GP / Kernel Ridge residual smoother:
    - For clean training rows: exact analytical LOO posterior mean (y - alpha / diag(A^-1)).
    - For masked training rows (storms/family holidays) & test rows: exact GP posterior mean K_* @ alpha.
    """
    n_c = K_clean.shape[0]
    A_inv = np.linalg.inv(K_clean + lam * np.eye(n_c))
    alpha = A_inv @ y_res_clean

    # Exact GP posterior for all train rows first, then replace clean rows with exact LOO
    tr_pred = K_tr_clean @ alpha
    diag_inv = np.clip(np.diag(A_inv), 1e-9, None)
    tr_pred[clean_idx] = y_res_clean - alpha / diag_inv
    te_pred = K_te_clean @ alpha
    return tr_pred, te_pred


def add_gp_weather_neighbors(tr, te, inner_splits=5):
    """
    v2026.3 orthogonal feature engine (built for maximum diversity vs. v2026.1 & v2026.2):
    1. Sqrt-space variance-stabilized 4-tree inner residualizer (CatBoost + LGB + XGB + HGB) with inner_splits=5.
    2. Joint-covariance GP/KRR temporal + 7-day periodic + weather residual interpolator (additive, tight, log-ratio).
    3. Cross-target momentum sharing between casual, registered, and direct rentals.
    """
    tr_out = tr.copy().reset_index(drop=True)
    te_out = te.copy().reset_index(drop=True)

    inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=42)
    base_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    base_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    gam_log_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    gam_log_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    gam_sq_tr = {tgt: np.zeros(len(tr_out), dtype=float) for tgt in ALL_TARGETS}
    gam_sq_te = {tgt: np.zeros(len(te_out), dtype=float) for tgt in ALL_TARGETS}
    w_tr_all = sample_weights(tr_out)
    gam_cols = GAM_SPLINE_NUM + GAM_LIN_COLS
    inner_seeds = (42, 2024)

    for tgt in ALL_TARGETS:
        z_log_all = np.log1p(tr_out[tgt].to_numpy(float))
        z_sq_all = np.sqrt(np.clip(tr_out[tgt].to_numpy(float), 0.0, None))
        for itr, iva in inner_kf.split(tr_out):
            X_itr, y_sq_itr, w_itr = tr_out.iloc[itr][BASE], z_sq_all[itr], w_tr_all[itr]
            X_iva = tr_out.iloc[iva][BASE]

            # Sqrt-space 4-tree residualizer (genuinely orthogonal to v2026.1/v2026.2 raw/Poisson trees)
            p_iva_acc = np.zeros(len(iva), dtype=float)
            p_te_acc = np.zeros(len(te_out), dtype=float)
            for s in inner_seeds:
                m_cat = CatBoostRegressor(
                    loss_function="RMSE", iterations=650, learning_rate=0.03, depth=4,
                    min_data_in_leaf=3, l2_leaf_reg=6.0, random_seed=s, verbose=0,
                ).fit(X_itr, y_sq_itr, sample_weight=w_itr)

                m_lgb = LGBMRegressor(
                    objective="regression", n_estimators=450, learning_rate=0.03, max_depth=4,
                    num_leaves=12, min_child_samples=3, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=5.0, random_state=s, verbose=-1,
                ).fit(X_itr, y_sq_itr, sample_weight=w_itr)

                m_xgb = XGBRegressor(
                    objective="reg:squarederror", n_estimators=450, learning_rate=0.03, max_depth=4,
                    min_child_weight=2, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                    random_state=s, n_jobs=-1,
                ).fit(X_itr, y_sq_itr, sample_weight=w_itr)

                m_hgb = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=300, learning_rate=0.03, max_leaf_nodes=12,
                    min_samples_leaf=3, l2_regularization=3.0, random_state=s,
                ).fit(X_itr, y_sq_itr, sample_weight=w_itr)

                p_iva_sq = (
                    0.35 * np.clip(m_cat.predict(X_iva), 0.0, None)
                    + 0.25 * np.clip(m_lgb.predict(X_iva), 0.0, None)
                    + 0.20 * np.clip(m_xgb.predict(X_iva), 0.0, None)
                    + 0.20 * np.clip(m_hgb.predict(X_iva), 0.0, None)
                )
                p_te_sq = (
                    0.35 * np.clip(m_cat.predict(te_out[BASE]), 0.0, None)
                    + 0.25 * np.clip(m_lgb.predict(te_out[BASE]), 0.0, None)
                    + 0.20 * np.clip(m_xgb.predict(te_out[BASE]), 0.0, None)
                    + 0.20 * np.clip(m_hgb.predict(te_out[BASE]), 0.0, None)
                )
                p_iva_acc += np.clip(np.square(p_iva_sq), 1.0, None) / len(inner_seeds)
                p_te_acc += np.clip(np.square(p_te_sq), 1.0, None) / len(inner_seeds)

            base_tr[tgt][iva] = p_iva_acc
            base_te[tgt] += p_te_acc / inner_splits

            # Dual Smooth GAMs
            m_glog = build_spline_gam()
            m_glog.fit(tr_out.iloc[itr][gam_cols], z_log_all[itr], reg__sample_weight=w_itr)
            gam_log_tr[tgt][iva] = np.clip(np.expm1(np.clip(m_glog.predict(tr_out.iloc[iva][gam_cols]), -1, 10.5)), 1.0, None)
            gam_log_te[tgt] += np.clip(np.expm1(np.clip(m_glog.predict(te_out[gam_cols]), -1, 10.5)), 1.0, None) / inner_splits

            m_gsq = build_spline_gam()
            m_gsq.fit(tr_out.iloc[itr][gam_cols], z_sq_all[itr], reg__sample_weight=w_itr)
            gam_sq_tr[tgt][iva] = np.square(np.clip(m_gsq.predict(tr_out.iloc[iva][gam_cols]), 0.0, None))
            gam_sq_te[tgt] += np.square(np.clip(m_gsq.predict(te_out[gam_cols]), 0.0, None)) / inner_splits

    # Mask storm dates and family holidays from the GP basis so they never poison normal neighbors
    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()
    tr_fam = tr_out["is_family_holiday"].to_numpy() == 1.0
    clean_mask = (~is_storm) & (~tr_fam)
    clean_idx = np.where(clean_mask)[0]
    tr_clean_df = tr_out.iloc[clean_idx]

    K_clean = _joint_gp_kernel(tr_clean_df, tr_clean_df)
    K_tr_clean = _joint_gp_kernel(tr_out, tr_clean_df)
    K_te_clean = _joint_gp_kernel(te_out, tr_clean_df)

    # Compact NW distances for local + YoY + median anchors
    tr_t = tr_out["t"].to_numpy(float)
    tr_wd = tr_out["is_workingday"].to_numpy()
    tr_temp = tr_out["temp_c"].to_numpy(float)
    tr_hum = tr_out["humidity_pct"].to_numpy(float)
    tr_wcode = tr_out["wcode"].to_numpy(float)

    def _weighted_avg(W, vals):
        W_sum = W.sum(axis=1)
        return np.divide(W @ vals, W_sum, out=np.full(W.shape[0], np.nan), where=W_sum > 1e-12)

    tr_feats, te_feats = {}, {}
    cols_by_tgt = {tgt: [] for tgt in ALL_TARGETS}

    def _add_pair(tgt, col_name, arr_tr, arr_te):
        tr_feats[col_name] = arr_tr
        te_feats[col_name] = arr_te
        cols_by_tgt[tgt].append(col_name)

    def _nw_dists(df, exclude_self):
        df_t = df["t"].to_numpy(float)
        d = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d[d == 0] = np.inf
        d[:, is_storm] = np.inf
        d[:, tr_fam] = np.inf

        same_wd = df["is_workingday"].to_numpy()[:, None] == tr_wd[None, :]
        d_wd = np.where(same_wd, d, np.inf)

        d_temp = np.abs(df["temp_c"].to_numpy(float)[:, None] - tr_temp[None, :])
        d_hum = np.abs(df["humidity_pct"].to_numpy(float)[:, None] - tr_hum[None, :])
        d_wc = (df["wcode"].to_numpy(float)[:, None] != tr_wcode[None, :]).astype(float)
        d_wea = (d / 45.0) + (d_temp / 6.0) + (d_hum / 12.0) + 1.8 * d_wc + 1.4 * (~same_wd).astype(float)
        d_wea[d == np.inf] = np.inf

        d_raw = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d_raw[d_raw == 0] = np.inf
        d_raw[:, is_storm] = np.inf
        d_yoy = np.abs(d_raw - 364.0)
        d_yoy = np.where(np.isfinite(d_raw) & (d_yoy <= 21.0), d_yoy, np.inf)
        return d, d_wd, d_wea, d_yoy

    d_tr, d_wd_tr, d_wea_tr, d_yoy_tr = _nw_dists(tr_out, exclude_self=True)
    d_te, d_wd_te, d_wea_te, d_yoy_te = _nw_dists(te_out, exclude_self=False)
    tr_fam_vec = tr_out["is_family_holiday"].to_numpy() == 1.0
    te_fam_vec = te_out["is_family_holiday"].to_numpy() == 1.0

    for tgt in ALL_TARGETS:
        yr = tr_out[tgt].to_numpy(float)
        b_tr = np.clip(base_tr[tgt], 10.0, None)
        b_te = np.clip(base_te[tgt], 10.0, None)

        res_clip = 2200.0 if tgt == "rentals" else 1800.0
        res_add = np.clip(yr - b_tr, -res_clip, res_clip)
        res_mul = np.clip(yr / b_tr, 0.45, 1.85)
        res_log = np.clip(np.log((yr + 15.0) / (b_tr + 15.0)), -0.75, 0.75)

        _add_pair(tgt, f"base_oof_{tgt}", b_tr, b_te)
        _add_pair(tgt, f"gam_log_{tgt}", gam_log_tr[tgt], gam_log_te[tgt])
        _add_pair(tgt, f"gam_sqrt_{tgt}", gam_sq_tr[tgt], gam_sq_te[tgt])

        # 1. Joint-Covariance GP Smoothers (exact LOO on train, exact posterior on test)
        gp_add_tr_r, gp_add_te_r = _gp_smooth_residuals(K_clean, K_tr_clean, K_te_clean, clean_idx, res_add[clean_idx], lam=0.65)
        gp_tight_tr_r, gp_tight_te_r = _gp_smooth_residuals(K_clean, K_tr_clean, K_te_clean, clean_idx, res_add[clean_idx], lam=0.25)
        gp_log_tr_r, gp_log_te_r = _gp_smooth_residuals(K_clean, K_tr_clean, K_te_clean, clean_idx, res_log[clean_idx], lam=0.55)

        gp_mul_tr = np.clip(b_tr * np.exp(np.clip(gp_log_tr_r, -0.65, 0.65)), 0.0, None)
        gp_mul_te = np.clip(b_te * np.exp(np.clip(gp_log_te_r, -0.65, 0.65)), 0.0, None)
        gp_add_tr = np.where(tr_fam_vec, gp_mul_tr, np.clip(b_tr + gp_add_tr_r, 0.0, None))
        gp_add_te = np.where(te_fam_vec, gp_mul_te, np.clip(b_te + gp_add_te_r, 0.0, None))
        gp_tight_tr = np.where(tr_fam_vec, gp_mul_tr, np.clip(b_tr + gp_tight_tr_r, 0.0, None))
        gp_tight_te = np.where(te_fam_vec, gp_mul_te, np.clip(b_te + gp_tight_te_r, 0.0, None))

        _add_pair(tgt, f"gp_add_{tgt}", gp_add_tr, gp_add_te)
        _add_pair(tgt, f"gp_tight_{tgt}", gp_tight_tr, gp_tight_te)
        _add_pair(tgt, f"gp_mul_{tgt}", gp_mul_tr, gp_mul_te)

        # 2. Compact Local + Weather + YoY + Median Anchors
        for tau in (1.5, 5.0):
            W_tr = np.where(np.isfinite(d_tr), np.exp(-d_tr / tau), 0.0)
            W_te = np.where(np.isfinite(d_te), np.exp(-d_te / tau), 0.0)
            a_tr = np.where(tr_fam_vec, b_tr * np.nan_to_num(_weighted_avg(W_tr, res_mul), nan=1.0), b_tr + np.nan_to_num(_weighted_avg(W_tr, res_add), nan=0.0))
            a_te = np.where(te_fam_vec, b_te * np.nan_to_num(_weighted_avg(W_te, res_mul), nan=1.0), b_te + np.nan_to_num(_weighted_avg(W_te, res_add), nan=0.0))
            m_tr = b_tr * np.nan_to_num(_weighted_avg(W_tr, res_mul), nan=1.0)
            m_te = b_te * np.nan_to_num(_weighted_avg(W_te, res_mul), nan=1.0)
            _add_pair(tgt, f"kadd_{tgt}_all_{tau}", a_tr, a_te)
            _add_pair(tgt, f"kmul_{tgt}_all_{tau}", m_tr, m_te)

        W_wea_tr = np.where(np.isfinite(d_wea_tr), np.exp(-d_wea_tr / 1.2), 0.0)
        W_wea_te = np.where(np.isfinite(d_wea_te), np.exp(-d_wea_te / 1.2), 0.0)
        kwea_tr = b_tr * np.nan_to_num(_weighted_avg(W_wea_tr, res_mul), nan=1.0)
        kwea_te = b_te * np.nan_to_num(_weighted_avg(W_wea_te, res_mul), nan=1.0)
        _add_pair(tgt, f"kwea_mul_{tgt}", kwea_tr, kwea_te)

        W_yoy_tr = np.where(np.isfinite(d_yoy_tr), np.exp(-d_yoy_tr / 5.0), 0.0)
        W_yoy_te = np.where(np.isfinite(d_yoy_te), np.exp(-d_yoy_te / 5.0), 0.0)
        _add_pair(tgt, f"kyoy_mul_{tgt}", b_tr * np.nan_to_num(_weighted_avg(W_yoy_tr, res_mul), nan=1.0), b_te * np.nan_to_num(_weighted_avg(W_yoy_te, res_mul), nan=1.0))

        ord_tr = np.argsort(d_wd_tr, axis=1)[:, :5]
        val_tr = np.isfinite(np.take_along_axis(d_wd_tr, ord_tr, axis=1))
        med_tr = np.where(tr_fam_vec, b_tr, b_tr + np.nan_to_num(np.nanmedian(np.where(val_tr, res_add[ord_tr], np.nan), axis=1), nan=0.0))

        ord_te = np.argsort(d_wd_te, axis=1)[:, :5]
        val_te = np.isfinite(np.take_along_axis(d_wd_te, ord_te, axis=1))
        med_te = np.where(te_fam_vec, b_te, b_te + np.nan_to_num(np.nanmedian(np.where(val_te, res_add[ord_te], np.nan), axis=1), nan=0.0))
        _add_pair(tgt, f"med_wd5_{tgt}", med_tr, med_te)

        # GP-led anchor for residual-target models
        tr_feats[f"anchor_{tgt}"] = 0.40 * gp_add_tr + 0.30 * gp_mul_tr + 0.15 * gp_tight_tr + 0.15 * kwea_tr
        te_feats[f"anchor_{tgt}"] = 0.40 * gp_add_te + 0.30 * gp_mul_te + 0.15 * gp_tight_te + 0.15 * kwea_te

    # 3. Cross-Target Momentum Sharing (compact, high-signal)
    reg_ratio_tr = tr_feats["gp_mul_registered"] / np.clip(tr_feats["base_oof_registered"], 10.0, None)
    reg_ratio_te = te_feats["gp_mul_registered"] / np.clip(te_feats["base_oof_registered"], 10.0, None)
    cas_ratio_tr = tr_feats["gp_mul_casual"] / np.clip(tr_feats["base_oof_casual"], 10.0, None)
    cas_ratio_te = te_feats["gp_mul_casual"] / np.clip(te_feats["base_oof_casual"], 10.0, None)

    _add_pair("casual", "x_reg_momentum", reg_ratio_tr, reg_ratio_te)
    _add_pair("registered", "x_cas_momentum", cas_ratio_tr, cas_ratio_te)
    _add_pair("rentals", "x_gp_split_sum_add", tr_feats["gp_add_casual"] + tr_feats["gp_add_registered"], te_feats["gp_add_casual"] + te_feats["gp_add_registered"])
    _add_pair("rentals", "x_gp_split_sum_mul", tr_feats["gp_mul_casual"] + tr_feats["gp_mul_registered"], te_feats["gp_mul_casual"] + te_feats["gp_mul_registered"])

    return (
        pd.concat([tr_out, pd.DataFrame(tr_feats, index=tr_out.index)], axis=1),
        pd.concat([te_out, pd.DataFrame(te_feats, index=te_out.index)], axis=1),
        cols_by_tgt,
    )


# ------------------------------------------------------------------ 3. Precompute CV Folds (Exact Winning 5x10 = 50 folds)
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)

folds = []
for tr_idx, va_idx in rkf.split(lab):
    tr_f, va_f, cols_by_tgt = add_gp_weather_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx], inner_splits=5)
    folds.append((tr_f, va_f, cols_by_tgt))

print(f"Precomputed {len(folds)} leak-free v2026.3 CV folds (Joint-GP + Sqrt-Base + Cross-Target).\n", flush=True)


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


# ------------------------------------------------------------------ 4. Model Builders
def build_cat(params, sub_tgt, seed=42, is_residual=False):
    loss = "RMSE" if is_residual else ("Poisson" if sub_tgt == "casual" else "RMSE")
    return CatBoostRegressor(**{**params, "loss_function": loss, "random_seed": seed, "verbose": 0})


def build_cat_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=CatBoostRegressor(**{**params, "loss_function": "RMSE", "random_seed": seed, "verbose": 0}),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )


def build_lgb(params, sub_tgt, seed=42, is_residual=False):
    obj = "regression" if is_residual else ("poisson" if sub_tgt == "casual" else "regression")
    return LGBMRegressor(**{**params, "objective": obj, "subsample_freq": 1, "random_state": seed, "verbose": -1})


def build_lgb_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=LGBMRegressor(**{**params, "objective": "regression", "subsample_freq": 1, "random_state": seed, "verbose": -1}),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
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


def build_huber(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), HuberRegressor(alpha=params["alpha"], epsilon=params["epsilon"], max_iter=1000))


def build_krr(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]))


def build_svr(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]))


def build_svr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"])),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )


def build_krr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"])),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )


def build_svr_log(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"])),
        func=_log1p_pos, inverse_func=_expm1_pos, check_inverse=False,
    )


def build_mlp(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(params["h1"], params["h2"]),
            activation="tanh", alpha=params["alpha"], learning_rate_init=params["lr"],
            max_iter=1000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
            random_state=seed,
        ),
    )


def build_gp(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=2.5, nu=1.5) + RBF(length_scale=2.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, random_state=seed,
        ),
    )


def build_bayes_ridge(params, sub_tgt, seed=42):
    return make_pipeline(StandardScaler(), BayesianRidge())


# ------------------------------------------------------------------ 5. Optuna Objectives
def tune_cat(trial, sub_tgt, mode="default"):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 1400, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 2, 12),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 35.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "random_strength": trial.suggest_float("random_strength", 0.5, 4.0),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_cat_sqrt(params, t, s), sub_tgt)
    is_res = mode == "residual"
    return eval_subtarget_cv(lambda t, s: build_cat(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res)


def tune_lgb(trial, sub_tgt, mode="default"):
    max_depth = trial.suggest_int("max_depth", 2, 6)
    max_leaves = min(24, 2 ** max_depth)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": max_depth,
        "num_leaves": trial.suggest_int("num_leaves", 4, max_leaves),
        "min_child_samples": trial.suggest_int("min_child_samples", 3, 20),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_lgb_sqrt(params, t, s), sub_tgt)
    is_res = mode == "residual"
    return eval_subtarget_cv(lambda t, s: build_lgb(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res)


def tune_xgb(trial, sub_tgt, mode="default"):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 18),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_xgb_sqrt(params, t, s), sub_tgt)
    is_res = mode == "residual"
    if (not is_res) and sub_tgt == "casual":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.55)
    return eval_subtarget_cv(lambda t, s: build_xgb(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res)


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


def tune_krr(trial, sub_tgt, is_residual=False):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 5.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_krr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual)


def tune_svr(trial, sub_tgt, is_residual=False):
    params = {
        "C": trial.suggest_float("C", 10.0, 5000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.0, 120.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual)


def tune_svr_sqrt(trial, sub_tgt):
    params = {
        "C": trial.suggest_float("C", 1.0, 400.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.05, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_svr_sqrt(params, t, s), sub_tgt, use_smooth=True)


def tune_krr_sqrt(trial, sub_tgt):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 2.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_krr_sqrt(params, t, s), sub_tgt, use_smooth=True)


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


# ------------------------------------------------------------------ 6. v2026.3 Ensemble
TARGET_TUNERS = {
    "casual": [
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 28),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 28),
        ("SVR_LOG",  tune_svr_log,  build_svr_log,  True,  False, False, 24),
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True, True, False, 28),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 26),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True, True, False, 26),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 26),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 24),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 22),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 22),
        ("XGB",      tune_xgb,      build_xgb,      False, False, False, 24),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 24),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, False, 20),
        ("MLP_RES",  tune_mlp_res,  build_mlp,      True,  True,  True,  18),
    ],
    "registered": [
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 28),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 28),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 28),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 28),
        ("HUBER",    tune_huber,    build_huber,    True,  False, False, 20),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, False, 20),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 24),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 24),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 24),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 24),
        ("LGB_RES",  lambda tr, t: tune_lgb(tr, t, "residual"), lambda p, t, s: build_lgb(p, t, s, True), False, True, False, 22),
        ("XGB",      tune_xgb,      build_xgb,      False, False, False, 26),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 26),
        ("XGB_RES",  lambda tr, t: tune_xgb(tr, t, "residual"), lambda p, t, s: build_xgb(p, t, s, True), False, True, False, 24),
    ],
    "rentals": [
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 28),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 28),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 28),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 28),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, False, 20),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 24),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 24),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 24),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 24),
        ("XGB",      tune_xgb,      build_xgb,      False, False, False, 26),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 26),
        ("XGB_RES",  lambda tr, t: tune_xgb(tr, t, "residual"), lambda p, t, s: build_xgb(p, t, s, True), False, True, False, 24),
    ],
}

AUTO_MODELS = [
    ("GP",    build_gp,          True, False, True),
    ("BAYES", build_bayes_ridge, True, False, False),
]


def optimize_blend_weights(oof_dict, y_true, mask, l2_penalty=8.0):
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

    for base_name, build_fn, use_smooth, is_res, drop_s in AUTO_MODELS:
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
    w_sub = optimize_blend_weights(oof_preds[sub_tgt], y_sub, is_clean_oof, l2_penalty=8.0)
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
print(f"v2026.3 Full OOF RMSE (incl. storms)        : {overall_oof:.2f}")
print(f"v2026.3 Storm-Free OOF RMSE                 : {clean_oof:.2f}")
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


# ------------------------------------------------------------------ 7. 15-Seed Full-Train + 5x10-Fold (50-Bag) Hybrid Fit
tr_full, te_full, cols_by_tgt_full = add_gp_weather_neighbors(lab, unl, inner_splits=5)
w_full = sample_weights(tr_full)
tr_full_clean = tr_full[~tr_full["date"].isin(STORM_DATES)].reset_index(drop=True)

pred_by_tgt = {}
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

        bag_kf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=777)
        n_bags = 50
        bag_p = np.zeros(len(te_full), dtype=float)
        for fold_i, (b_idx, _) in enumerate(bag_kf.split(tr_use)):
            tr_b = tr_use.iloc[b_idx]
            w_b = w_use[b_idx]
            if is_res:
                y_b = tr_b[sub_tgt].to_numpy(float) - tr_b[anchor_col].to_numpy(float)
                mb = fit_with_weights(build_fn(params, sub_tgt, 42 + fold_i), tr_b[cols], y_b, w_b)
                pb = np.clip(te_full[anchor_col].to_numpy(float) + mb.predict(te_full[cols]), 0, None)
            else:
                mb = fit_with_weights(build_fn(params, sub_tgt, 42 + fold_i), tr_b[cols], tr_b[sub_tgt], w_b)
                pb = np.clip(mb.predict(te_full[cols]), 0, None)
            bag_p += pb / float(n_bags)
        sub_fold_blend += w * bag_p

    pred_by_tgt[sub_tgt] = 0.80 * sub_full_blend + 0.20 * sub_fold_blend

final_pred = alpha_split * (pred_by_tgt["casual"] + pred_by_tgt["registered"]) + (1.0 - alpha_split) * pred_by_tgt["rentals"]

unl["rentals"] = np.rint(np.clip(final_pred, 0, None)).astype(int)
submission = test[["row_id"]].merge(unl[["row_id", "rentals"]], on="row_id", how="left")
assert submission["rentals"].notna().all() and len(submission) == len(test)
submission["rentals"] = submission["rentals"].astype(int)

oof_tag = int(round(clean_oof))
out_path = f"{PRED_DIR}/submission_v2026_3_oof_{oof_tag}.csv"
submission.to_csv(out_path, index=False)
print(f"\nSaved standalone v2026.3 integer submission to: {out_path}")
print(submission.head())

# Clean Elite Blends (ONLY with v2026.2 [410.78] and v2026.1 [413.90] — never older weak runs)
def _latest(pattern):
    cands = glob.glob(f"{PRED_DIR}/{pattern}") + glob.glob(f"{PATH}/{pattern}")
    return max(cands, key=os.path.getmtime) if cands else None

p_v2 = _latest("submission_v2026_2_oof_*.csv")
p_v1 = _latest("submission_v2026_1_oof_*.csv")
v3_vals = submission.set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)

if p_v2:
    v2_vals = pd.read_csv(p_v2).set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
    b23 = pd.DataFrame({
        "row_id": test["row_id"].to_numpy(),
        "rentals": np.rint(np.clip(0.50 * v3_vals + 0.50 * v2_vals, 0, None)).astype(int),
    })
    p23 = f"{PRED_DIR}/submission_v2026_3_plus_v2026_2.csv"
    b23.to_csv(p23, index=False)
    print(f"Saved 50/50 v2026.3 + v2026.2 blend to: {p23} (MAD={np.mean(np.abs(v3_vals - v2_vals)):.1f})")

    if p_v1:
        v1_vals = pd.read_csv(p_v1).set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
        trio = pd.DataFrame({
            "row_id": test["row_id"].to_numpy(),
            "rentals": np.rint(np.clip(0.40 * v3_vals + 0.35 * v2_vals + 0.25 * v1_vals, 0, None)).astype(int),
        })
        ptrio = f"{PRED_DIR}/submission_v2026_3_elite_trio.csv"
        trio.to_csv(ptrio, index=False)
        print(f"Saved 3-way elite trio (0.40 v2026.3 + 0.35 v2026.2 + 0.25 v2026.1) to: {ptrio}")