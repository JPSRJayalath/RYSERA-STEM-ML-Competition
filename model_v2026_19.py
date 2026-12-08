"""
Bike-rental pipeline v2026.11  =  your v2026.10 modelling code  +  a trustworthy-validation harness.
 
NO model, feature or Optuna search space was changed. Every edit is tagged [CHG-n] in a comment:
 
  [CHG-1]  Validation protocol: outer K=10 (was 5), 3 repeats (was 10) so validation days see ~72% labelled neighbours
           (K=5 gives 64%, the real test sees ~80%); the 3 storm days are PINNED into the training side of every split,
           because they are labelled train rows and can never be test rows -> every validation row is a row the
           leaderboard could contain, and no storm mask is needed to report the primary score.
  [CHG-2]  Optuna objective = pooled RMSE over all validation rows (was the mean of per-fold RMSEs).
  [CHG-3]  Stale-params bug: the old code compared the new study's best value with an RMSE stored under a PREVIOUS
           protocol and silently kept old params whenever the protocol change raised the CV error.
  [CHG-4]  Deterministic models (SVR/KRR/SPLINE/GP) are fitted once, not 25 identical times, in the final fit.
  [CHG-5]  fit_with_weights still falls back to an unweighted fit, but now says so (once per model class).
  [CHG-6]  Diagnostics: DATA CHECK block, label-density comparison (test vs validation), kernel-feature parity report,
           top error days.
  [CHG-7]  Blend weights + alpha are also CROSS-FITTED over groups of days -> honest ensemble RMSE (the old number used
           weights fitted on the same OOF rows it scored).
  [CHG-8]  OOF table written to predictions/oof_<RUN_TAG>.csv for paired before/after tests (compare_oof.py).
  [CHG-9]  Submission recipe is now a function; optional RECIPE_CHECK_FOLDS validates it on held-out days (the old CV
           only validated single-shuffle features / one seed / one fit, never the recipe that was submitted).
  [CHG-10] The 50/50 blend with an old v7 file (glob + mtime, unvalidated) is OFF by default (WRITE_LEGACY_BLEND=1).
  [CHG-11] Paths/switches overridable by environment variables; params file is backed up; dead code removed.
  [CHG-12] Per-model OOF predictions are exported (oof_models_<RUN_TAG>.csv) so blending experiments run offline in
           seconds with blend_lab.py instead of re-fitting models;
           BLEND_WEIGHTS_FILE=w.json makes the final recipe use weights exported by blend_lab.py.
 
Environment switches (all optional):
  OUTER_SPLITS=10 OUTER_REPEATS=3 FOLD_SEED=1010  PIN_STORMS_TO_TRAIN=1  POOLED_OBJECTIVE=1  STORM_WEIGHT=0.10
  EVAL_ONLY=1      reuse the saved params (no Optuna) and only evaluate -> cheap "before" numbers and K-sweeps
  BUILD_SUBMISSION=0/1  (default: 1 unless EVAL_ONLY)      RECIPE_CHECK_FOLDS=0..N     RUN_TAG=v2026_11
  QUICK=1          tiny models/trials for a smoke test       BASE_DIR=...   STATE_FILE=...
 
Legacy protocol (should reproduce the old ~490 storm-free OOF when run with EVAL_ONLY=1 and your old params file):
  OUTER_SPLITS=5 OUTER_REPEATS=10 PIN_STORMS_TO_TRAIN=0 POOLED_OBJECTIVE=0 EVAL_ONLY=1
"""
import glob
import json
import os
import shutil
import warnings
 
warnings.filterwarnings("ignore")  # kept from v2026.10; remove it while debugging, it also hides sklearn/optuna warnings
 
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
 
# ------------------------------------------------------------------ CONFIG [CHG-11]
BASE_DIR = os.environ.get("BASE_DIR", "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition")
PATH = f"{BASE_DIR}/datasets"
PRED_DIR = f"{BASE_DIR}/predictions"
os.makedirs(PRED_DIR, exist_ok=True)
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # notebook / REPL
    _HERE = os.getcwd()
STATE_FILE = os.environ.get("STATE_FILE", os.path.join(_HERE, "data_v2026_10.json"))
SEEDS = (1010, 42, 101, 2024, 777, 999, 13, 314, 555, 888, 1234, 7, 99, 2025, 333, 618, 21, 84, 512, 1024, 2026, 73, 199, 409, 821)
 
 
def _flag(name, default):
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes")
 
 
OUTER_SPLITS = int(os.environ.get("OUTER_SPLITS", 10))          # [CHG-1] was 5
OUTER_REPEATS = int(os.environ.get("OUTER_REPEATS", 3))         # [CHG-1] was 10 (same ~585 distinct days either way)
FOLD_SEED = int(os.environ.get("FOLD_SEED", 1010))
PIN_STORMS_TO_TRAIN = _flag("PIN_STORMS_TO_TRAIN", True)        # [CHG-1]
POOLED_OBJECTIVE = _flag("POOLED_OBJECTIVE", True)              # [CHG-2]
STORM_WEIGHT = float(os.environ.get("STORM_WEIGHT", 0.10))      # was hard-coded 0.10; now an A/B knob
EVAL_ONLY = _flag("EVAL_ONLY", False)
BUILD_SUBMISSION = _flag("BUILD_SUBMISSION", not EVAL_ONLY)
RECIPE_CHECK_FOLDS = int(os.environ.get("RECIPE_CHECK_FOLDS", 0))
WRITE_LEGACY_BLEND = _flag("WRITE_LEGACY_BLEND", False)         # [CHG-10]
BLEND_WEIGHTS_FILE = os.environ.get("BLEND_WEIGHTS_FILE", "")      # [CHG-12] weights exported by blend_lab.py
QUICK = _flag("QUICK", False)
RUN_TAG = os.environ.get("RUN_TAG", "v2026_11")
INNER_SPLITS = 3 if QUICK else 5
_Q = 0.08 if QUICK else 1.0
if QUICK:
    SEEDS = SEEDS[:2]
PROTOCOL = (f"K{OUTER_SPLITS}x{OUTER_REPEATS}_seed{FOLD_SEED}_pin{int(PIN_STORMS_TO_TRAIN)}"
            f"_pooled{int(POOLED_OBJECTIVE)}_sw{STORM_WEIGHT}")
 
 
def _q(n):
    """Scale an iteration count down in QUICK (smoke-test) mode; identity otherwise."""
    return max(10, int(round(n * _Q)))
 
 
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
            if not os.path.exists(path + ".bak"):  # [CHG-11] never lose the params of the old protocol
                shutil.copy(path, path + ".bak")
            return data
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Could not read {path} ({e}). Starting fresh.")
    return {"models": {}, "ensemble": {}}
 
 
def save_state(state, path=STATE_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
 
 
# ------------------------------------------------------------------ 1. Forensic Load & Clean (Exact v2026.1)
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
 
 
# ------------------------------------------------------------------ 2. Feature Engineering (v2026.1 + Humidity Front Delta)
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
# Verified -0.109 residual correlation with registered rentals (rain-front arrival signal)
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
 
# Keep SMOOTH_BASE compact so SVR/KRR/GP distance metrics stay sharp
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
 
 
def build_spline_gam():
    pre = ColumnTransformer([
        ("spl", make_pipeline(StandardScaler(), SplineTransformer(n_knots=7, degree=3, include_bias=False)), GAM_SPLINE_NUM),
        ("lin", StandardScaler(), GAM_LIN_COLS),
    ])
    return Pipeline([("pre", pre), ("reg", RidgeCV(alphas=np.logspace(-1, 3.5, 35)))])
 
 
def sample_weights(df):
    w = np.ones(len(df), dtype=float)
    w[df["date"].isin(STORM_DATES).to_numpy()] = STORM_WEIGHT
    return w
 
 
_UNWEIGHTED_WARNED = set()
 
 
def _final_estimator_name(model):
    m = model.regressor if isinstance(model, TransformedTargetRegressor) else model
    if isinstance(m, Pipeline):
        m = m.steps[-1][1]
    return type(m).__name__
 
 
def _note_unweighted(model, w):
    """[CHG-5] The fallback below used to be silent; announce it once per model class when weights actually mattered."""
    if np.any(np.asarray(w) != 1.0):
        name = _final_estimator_name(model)
        if name not in _UNWEIGHTED_WARNED:
            _UNWEIGHTED_WARNED.add(name)
            print(f"[WARN] {name} cannot take sample_weight -> fitted UNWEIGHTED (storm down-weighting not applied).", flush=True)
 
 
def fit_with_weights(model, X, y, w):
    if isinstance(model, TransformedTargetRegressor):
        inner = model.regressor
        if isinstance(inner, Pipeline):
            last_step = inner.steps[-1][0]
            try:
                return model.fit(X, y, **{f"{last_step}__sample_weight": w})
            except (TypeError, ValueError):
                _note_unweighted(model, w)
                return model.fit(X, y)
        try:
            return model.fit(X, y, sample_weight=w)
        except (TypeError, ValueError):
            _note_unweighted(model, w)
            return model.fit(X, y)
    if isinstance(model, Pipeline):
        last_step = model.steps[-1][0]
        try:
            return model.fit(X, y, **{f"{last_step}__sample_weight": w})
        except (TypeError, ValueError):
            _note_unweighted(model, w)
            return model.fit(X, y)
    try:
        return model.fit(X, y, sample_weight=w)
    except (TypeError, ValueError):
        _note_unweighted(model, w)
        return model.fit(X, y)
 
 
ALL_TARGETS = ("casual", "registered", "rentals")
 
 
def add_kernel_weather_neighbors(tr, te, inner_splits=INNER_SPLITS, inner_seed=1010):
    """
    v2026.2 (r2) leak-free feature builder:
    - Strictly keeps inner_splits=5 (proven to match test.csv's 20% missing-neighbor density).
    - Builds weather-normalized kernels for casual, registered, AND direct rentals (total).
    - Adds d_dow tau=7.0 to capture the strong lag +/- 7 same-weekday correlation (0.333 on casual).
    (unchanged in v2026.11 apart from _q(): model sizes are only shrunk when QUICK=1)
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
                    iterations=_q(650), learning_rate=0.03, depth=4, min_data_in_leaf=3,
                    l2_leaf_reg=6.0, random_seed=s, verbose=0,
                ).fit(X_itr, y_itr, sample_weight=w_itr)
 
                m_lgb = LGBMRegressor(
                    objective="poisson" if tgt == "casual" else "regression",
                    n_estimators=_q(450), learning_rate=0.03, max_depth=4, num_leaves=12,
                    min_child_samples=3, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_lambda=5.0, random_state=s, verbose=-1,
                ).fit(X_itr, y_itr, sample_weight=w_itr)
 
                xgb_kw = dict(
                    objective="reg:tweedie" if tgt == "casual" else "reg:squarederror",
                    n_estimators=_q(450), learning_rate=0.03, max_depth=4, min_child_weight=2,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                    random_state=s, n_jobs=-1,
                )
                if tgt == "casual":
                    xgb_kw["tweedie_variance_power"] = 1.25
                m_xgb = XGBRegressor(**xgb_kw).fit(X_itr, y_itr, sample_weight=w_itr)
 
                m_hgb = HistGradientBoostingRegressor(
                    loss="poisson" if tgt == "casual" else "squared_error",
                    max_iter=_q(300), learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=3,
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
 
            # Orthogonal Log-GAM & Sqrt-GAM features
            m_glog = build_spline_gam()
            m_glog.fit(tr_out.iloc[itr][gam_cols], z_log_all[itr], reg__sample_weight=w_itr)
            gam_log_tr[tgt][iva] = np.clip(np.expm1(np.clip(m_glog.predict(tr_out.iloc[iva][gam_cols]), -1, 10.5)), 1.0, None)
            gam_log_te[tgt] += np.clip(np.expm1(np.clip(m_glog.predict(te_out[gam_cols]), -1, 10.5)), 1.0, None) / inner_splits
 
            m_gsq = build_spline_gam()
            m_gsq.fit(tr_out.iloc[itr][gam_cols], z_sq_all[itr], reg__sample_weight=w_itr)
            gam_sq_tr[tgt][iva] = np.square(np.clip(m_gsq.predict(tr_out.iloc[iva][gam_cols]), 0.0, None))
            gam_sq_te[tgt] += np.square(np.clip(m_gsq.predict(te_out[gam_cols]), 0.0, None)) / inner_splits
 
    is_storm = tr_out["date"].isin(STORM_DATES).to_numpy()
    tr_fam = tr_out["is_family_holiday"].to_numpy() == 1.0
    tr_t = tr_out["t"].to_numpy(float)
    tr_wd = tr_out["is_workingday"].to_numpy()
    tr_dow = tr_out["dow"].to_numpy()
    tr_temp = tr_out["temp_c"].to_numpy(float)
    tr_hum = tr_out["humidity_pct"].to_numpy(float)
    tr_wcode = tr_out["wcode"].to_numpy(float)
 
    def _weighted_avg(W, vals):
        W_sum = W.sum(axis=1)
        return np.divide(W @ vals, W_sum, out=np.full(W.shape[0], np.nan), where=W_sum > 1e-12)
 
    def _compute(df, df_base, df_glog, df_gsq, exclude_self):
        feats = {}
        df_t = df["t"].to_numpy(float)
        df_fam = df["is_family_holiday"].to_numpy() == 1.0
 
        d = np.abs(df_t[:, None] - tr_t[None, :])
        if exclude_self:
            d[d == 0] = np.inf
        d[:, is_storm] = np.inf
        d[:, tr_fam] = np.inf
 
        same_wd = df["is_workingday"].to_numpy()[:, None] == tr_wd[None, :]
        same_dow = df["dow"].to_numpy()[:, None] == tr_dow[None, :]
        d_wd = np.where(same_wd, d, np.inf)
        d_dow = np.where(same_dow, d, np.inf)
 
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
 
        cols_by_tgt = {tgt: [] for tgt in ALL_TARGETS}
        for tgt in ALL_TARGETS:
            yr = tr_out[tgt].to_numpy(float)
            b_tr = np.clip(base_tr[tgt], 10.0, None)
            b_df = np.clip(df_base[tgt], 10.0, None)
 
            res_clip = 2200.0 if tgt == "rentals" else 1800.0
            res_add = np.clip(yr - b_tr, -res_clip, res_clip)
            res_mul = np.clip(yr / b_tr, 0.45, 1.85)
 
            def _add(col_name, arr):
                feats[col_name] = arr
                cols_by_tgt[tgt].append(col_name)
 
            _add(f"base_oof_{tgt}", b_df)
            _add(f"gam_log_{tgt}", df_glog[tgt])
            _add(f"gam_sqrt_{tgt}", df_gsq[tgt])
 
            # Exact v2026.1 scales + d_dow tau=7.0 for strong lag +/-7 same-weekday signal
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
 
            feats[f"anchor_{tgt}"] = (
                0.30 * feats[f"kadd_{tgt}_all_4.5"]
                + 0.30 * feats[f"kmul_{tgt}_all_4.5"]
                + 0.15 * feats[f"kadd_{tgt}_all_14.0"]
                + 0.15 * feats[f"kwea_mul_{tgt}"]
                + 0.10 * feats[f"med_wd5_{tgt}"]
            )
 
        return pd.DataFrame(feats, index=df.index), cols_by_tgt
 
    tr_nb, cols_by_tgt = _compute(tr_out, base_tr, gam_log_tr, gam_sq_tr, exclude_self=True)
    te_nb, _ = _compute(te_out, base_te, gam_log_te, gam_sq_te, exclude_self=False)
    return pd.concat([tr_out, tr_nb], axis=1), pd.concat([te_out, te_nb], axis=1), cols_by_tgt
 
 
# ------------------------------------------------------------------ 3. Outer CV folds  [CHG-1] [CHG-6]
lab = full[full["is_train"] == 1].reset_index(drop=True)
unl = full[full["is_train"] == 0].reset_index(drop=True)
 
 
def neighbor_label_density(t_targets, t_labeled, t_lo, t_hi, window=3):
    """Average share of the +/-window calendar-day neighbours of each target day whose label is available."""
    lab_set = {int(x) for x in t_labeled}
    shares = []
    for t0 in t_targets:
        t0 = int(t0)
        nb = [t0 + k for k in range(-window, window + 1) if k != 0 and t_lo <= t0 + k <= t_hi]
        shares.append(np.mean([x in lab_set for x in nb]))
    return float(np.mean(shares))
 
 
def data_check(lab_df, unl_df):
    """[CHG-6] Prints the facts the validation design silently relies on. Paste this block when asking for review."""
    t_lo = int(min(lab_df["t"].min(), unl_df["t"].min()))
    t_hi = int(max(lab_df["t"].max(), unl_df["t"].max()))
    all_dates = pd.concat([lab_df["date"], unl_df["date"]])
    print("---------------- DATA CHECK ----------------")
    print(f"labelled rows={len(lab_df)}  test rows={len(unl_df)}  test share={len(unl_df) / (len(lab_df) + len(unl_df)):.3f}")
    print(f"dates {all_dates.min().date()} .. {all_dates.max().date()} | unique={all_dates.is_unique} | "
          f"distinct days={all_dates.nunique()} of {t_hi - t_lo + 1} calendar days")
    if not all_dates.is_unique:
        print("[WARN] duplicate dates: the +/-day neighbour logic (distance 0 == 'self') assumes one row per day.")
    in_lab = sorted(d.date().isoformat() for d in STORM_DATES if lab_df["date"].eq(d).any())
    in_test = sorted(d.date().isoformat() for d in STORM_DATES if unl_df["date"].eq(d).any())
    print(f"storm dates in labelled set: {in_lab} | storm dates in TEST: {in_test}")
    if in_test:
        print("[WARN] a storm date is a TEST row; the 'storm days are train-only' premise of PIN_STORMS_TO_TRAIN is false.")
    dens = neighbor_label_density(unl_df["t"], lab_df["t"], t_lo, t_hi)
    print(f"label density around TEST days (+/-3d window): {dens:.3f}")
    return dens, t_lo, t_hi
 
 
def make_outer_splits(lab_df, n_splits, n_repeats, seed, pin_storms):
    """Repeated K-fold over the labelled days. With pin_storms the storm rows are added to every TRAINING index set and
    never appear in a validation fold (legacy behaviour = pin_storms False reproduces the old fold assignment)."""
    storm_idx = np.flatnonzero(lab_df["date"].isin(STORM_DATES).to_numpy()) if pin_storms else np.array([], dtype=int)
    pool = np.setdiff1d(np.arange(len(lab_df)), storm_idx)
    for tr_p, va_p in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(pool):
        yield np.sort(np.concatenate([pool[tr_p], storm_idx])), pool[va_p]
 
 
dens_test, T_LO, T_HI = data_check(lab, unl)
print(f"PROTOCOL: {PROTOCOL} | QUICK={QUICK} EVAL_ONLY={EVAL_ONLY}", flush=True)
 
outer_idx = list(make_outer_splits(lab, OUTER_SPLITS, OUTER_REPEATS, FOLD_SEED, PIN_STORMS_TO_TRAIN))
folds = []
for tr_idx, va_idx in outer_idx:
    tr_f, va_f, cols_by_tgt = add_kernel_weather_neighbors(lab.iloc[tr_idx], lab.iloc[va_idx], inner_splits=INNER_SPLITS)
    folds.append((tr_f, va_f, cols_by_tgt))
 
dens_cv = float(np.mean([neighbor_label_density(va_f["t"], tr_f["t"], T_LO, T_HI) for tr_f, va_f, _ in folds[:3]]))
print(f"label density around VALIDATION days with K={OUTER_SPLITS}: {dens_cv:.3f}   (test: {dens_test:.3f})")
print(f"Precomputed {len(folds)} leak-free outer folds ({OUTER_SPLITS}-fold x {OUTER_REPEATS} repeats).\n", flush=True)
 
 
def feature_parity_report(fold_list, n_folds=5):
    """[CHG-6] Training-row kernel features are built from neighbours' OOF residuals, and those OOF base models were trained
    on the target row itself (4 of 5 inner folds); validation rows have no such dependence. If the correlation between a
    row's own residual and its neighbour-residual feature differs a lot between train and validation rows, stage 2 is
    learning from a feature that behaves differently at test time."""
    print("---------------- FEATURE PARITY: corr(own residual, neighbour-residual feature) ----------------")
    for tgt in ALL_TARGETS:
        col, base = f"kadd_{tgt}_all_4.5", f"base_oof_{tgt}"
        rows = []
        for tr_f, va_f, _ in fold_list[:n_folds]:
            r = []
            for d in (tr_f, va_f):
                keep = (~d["date"].isin(STORM_DATES)) & (d["is_family_holiday"] == 0)
                e = (d.loc[keep, tgt] - d.loc[keep, base]).to_numpy(float)
                f = (d.loc[keep, col] - d.loc[keep, base]).to_numpy(float)
                r.append(np.corrcoef(e, f)[0, 1])
            rows.append(r)
        a = np.nanmean(np.array(rows), axis=0)
        print(f"  {tgt:10s} train rows: {a[0]:.3f}   validation rows: {a[1]:.3f}")
 
 
feature_parity_report(folds)
 
 
def get_cols(cols_by_tgt, sub_tgt, use_smooth):
    nb = cols_by_tgt[sub_tgt]
    return (SMOOTH_BASE + nb) if use_smooth else (BASE + nb)
 
 
def eval_subtarget_cv(build_fn, sub_tgt, use_smooth=False, is_residual=False, drop_storms_fit=False, return_oof=False):
    fold_rmses, oof_list = [], []
    se_sum, n_sum = 0.0, 0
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
 
        # With PIN_STORMS_TO_TRAIN no storm row is ever a validation row, so this mask is a no-op; it only matters in legacy mode.
        clean_va = ~va_f["date"].isin(STORM_DATES).to_numpy()
        err = va_f[sub_tgt].to_numpy(float)[clean_va] - pred[clean_va]
        fold_rmses.append(float(np.sqrt(np.mean(err ** 2))))
        se_sum += float(np.sum(err ** 2))
        n_sum += int(err.size)
        oof_list.append(pred)
    # [CHG-2] pooled RMSE = what the leaderboard computes (one sqrt over one mean), not a mean of per-fold RMSEs
    score = float(np.sqrt(se_sum / n_sum)) if POOLED_OBJECTIVE else float(np.mean(fold_rmses))
    if return_oof:
        return score, np.concatenate(oof_list)
    return score
 
 
# ------------------------------------------------------------------ 4. Model Builders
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
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )
 
 
def build_krr_sqrt(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            KernelRidge(alpha=params["alpha"], kernel="rbf", gamma=params["gamma"]),
        ),
        func=_sqrt_pos, inverse_func=_sq_pos, check_inverse=False,
    )
 
 
def build_svr_log(params, sub_tgt, seed=42):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
        ),
        func=_log1p_pos, inverse_func=_expm1_pos, check_inverse=False,
    )
 
 
def build_mlp(params, sub_tgt, seed=42):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(params["h1"], params["h2"]),
            activation="tanh",
            alpha=params["alpha"],
            learning_rate_init=params["lr"],
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=seed,
        ),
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
 
 
# ------------------------------------------------------------------ 5. Optuna Objectives (unchanged; tune_huber / build_bayes_ridge were dead code and are gone)
def tune_cat(trial, sub_tgt, mode="default"):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 1400, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 2, 12),  # NOTE: per CatBoost docs only used by Lossguide/Depthwise
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 35.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "random_strength": trial.suggest_float("random_strength", 0.5, 4.0),
    }
    if mode == "sqrt":
        return eval_subtarget_cv(lambda t, s: build_cat_sqrt(params, t, s), sub_tgt)
    is_res = mode == "residual"
    return eval_subtarget_cv(
        lambda t, s: build_cat(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res
    )
 
 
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
    return eval_subtarget_cv(
        lambda t, s: build_lgb(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res
    )
 
 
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
    return eval_subtarget_cv(
        lambda t, s: build_xgb(params, t, s, is_residual=is_res), sub_tgt, is_residual=is_res
    )
 
 
def tune_spline(trial, sub_tgt):
    params = {
        "n_knots": trial.suggest_int("n_knots", 4, 8),
        "degree": trial.suggest_int("degree", 2, 3),
        "alpha": trial.suggest_float("alpha", 5.0, 5000.0, log=True),
    }
    return eval_subtarget_cv(lambda t, s: build_spline(params, t, s), sub_tgt, use_smooth=True)
 
 
def tune_krr(trial, sub_tgt, is_residual=False):
    params = {
        "alpha": trial.suggest_float("alpha", 1e-3, 5.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_krr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual
    )
 
 
def tune_svr(trial, sub_tgt, is_residual=False):
    params = {
        "C": trial.suggest_float("C", 10.0, 5000.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1.0, 120.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 0.12, log=True),
    }
    return eval_subtarget_cv(
        lambda t, s: build_svr(params, t, s), sub_tgt, use_smooth=True, is_residual=is_residual
    )
 
 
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
        lambda t, s: build_mlp(params, t, s),
        sub_tgt, use_smooth=True, is_residual=True, drop_storms_fit=True,
    )
 
 
# ------------------------------------------------------------------ 6. v2026.2 (r2) Dual-Path Ensemble (unchanged model list):
# Path A: casual + registered (v2026.1 winners + LGB_SQRT & CAT_SQRT)
# Path B: direct rentals (optimizes total RMSE directly to cancel +0.206 cross-target error covariance)
TARGET_TUNERS = {
    "casual": [
        ("SVR_RES",  lambda tr, t: tune_svr(tr, t, True), build_svr, True, True, False, 38),
        ("KRR_RES",  lambda tr, t: tune_krr(tr, t, True), build_krr, True, True, False, 36),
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
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 36),
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 36),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 34),t
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 34),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 34),
        ("LGB_RES",  lambda tr, t: tune_lgb(tr, t, "residual"), lambda p, t, s: build_lgb(p, t, s, True), False, True, False, 30),
        ("XGB",      tune_xgb,      build_xgb,      False, False, False, 34),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 34),
    ],
    "rentals": [
        ("KRR",      tune_krr,      build_krr,      True,  False, False, 38),
        ("KRR_SQRT", tune_krr_sqrt, build_krr_sqrt, True,  False, False, 38),
        ("SVR",      tune_svr,      build_svr,      True,  False, False, 36),
        ("SVR_SQRT", tune_svr_sqrt, build_svr_sqrt, True,  False, False, 38),
        ("SPLINE",   tune_spline,   build_spline,   True,  False, False, 30),
        ("CAT",      tune_cat,      build_cat,      False, False, False, 32),
        ("CAT_SQRT", lambda tr, t: tune_cat(tr, t, "sqrt"), build_cat_sqrt, False, False, False, 32),
        ("LGB",      tune_lgb,      build_lgb,      False, False, False, 32),
        ("LGB_SQRT", lambda tr, t: tune_lgb(tr, t, "sqrt"), build_lgb_sqrt, False, False, False, 32),
        ("XGB_SQRT", lambda tr, t: tune_xgb(tr, t, "sqrt"), build_xgb_sqrt, False, False, False, 34),
        ("XGB_RES",  lambda tr, t: tune_xgb(tr, t, "residual"), lambda p, t, s: build_xgb(p, t, s, True), False, True, False, 32),
    ],
}
 
AUTO_MODELS_BY_TGT = {
    "casual": [("GP", build_gp, True, False, True)],
    "registered": [],
    "rentals": [("GP", build_gp, True, False, True)],
}
 
 
def optimize_blend_weights(oof_dict, y_true, mask, l2_penalty=14.0):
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
 
 
def crossfit_blend(oof_preds_, y_by_tgt_, dates, mask, n_groups=5, l2_penalty=22.0, seed=0):
    """[CHG-7] Honest ensemble estimate: for every group of DAYS, the blend weights and alpha are fitted on the OTHER days'
    OOF rows only, then applied to the held-out group (all repeats of a day stay in one group)."""
    days = np.unique(dates)
    perm = np.random.default_rng(seed).permutation(len(days))
    grp = pd.Series(perm % n_groups, index=pd.DatetimeIndex(days)).reindex(pd.DatetimeIndex(dates)).to_numpy()
    total = np.zeros(len(dates), dtype=float)
    for g in range(n_groups):
        fit = mask & (grp != g)
        hold = grp == g
        blends = {}
        for tgt in ALL_TARGETS:
            w = optimize_blend_weights(oof_preds_[tgt], y_by_tgt_[tgt], fit, l2_penalty=l2_penalty)
            blends[tgt] = sum(w[n] * oof_preds_[tgt][n] for n in w)
        split = blends["casual"] + blends["registered"]
        a = minimize_scalar(
            lambda a_: root_mean_squared_error(
                y_by_tgt_["rentals"][fit], a_ * split[fit] + (1.0 - a_) * blends["rentals"][fit]
            ),
            bounds=(0.40, 1.0), method="bounded",
        ).x
        total[hold] = a * split[hold] + (1.0 - a) * blends["rentals"][hold]
    return total
 
 
dates_oof = np.concatenate([va_f["date"].to_numpy() for _, va_f, _ in folds])
is_clean_oof = ~pd.Series(dates_oof).isin(STORM_DATES).to_numpy()
y_by_tgt = {t: np.concatenate([va_f[t].to_numpy(float) for _, va_f, _ in folds]) for t in ALL_TARGETS}
 
state = load_saved_state(STATE_FILE)
best_configs = {tgt: {} for tgt in ALL_TARGETS}
oof_preds = {tgt: {} for tgt in ALL_TARGETS}
blend_weights = {}
oof_blends = {}
 
 
def _persist():
    if not EVAL_ONLY:  # EVAL_ONLY must never touch the params file
        save_state(state, STATE_FILE)
 
 
for sub_tgt in ALL_TARGETS:
    print(f"================ {'EVALUATING' if EVAL_ONLY else 'TUNING'} TARGET: {sub_tgt.upper()} ================", flush=True)
    for base_name, tune_fn, build_fn, use_smooth, is_res, drop_s, n_trials in TARGET_TUNERS[sub_tgt]:
        key = f"{base_name}_{sub_tgt}"
        prev_entry = state["models"].get(key)
        prev_params = prev_entry.get("best_params") if prev_entry else None
 
        if EVAL_ONLY:
            if not prev_params:
                raise RuntimeError(f"EVAL_ONLY=1 needs saved params for {key} in {STATE_FILE}")
            chosen_params = prev_params
        else:
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1010))
            if prev_params:
                study.enqueue_trial(prev_params)  # warm start only: it is re-evaluated under the CURRENT protocol
 
            study.optimize(
                lambda trial: tune_fn(trial, sub_tgt),
                n_trials=2 if QUICK else n_trials,
                show_progress_bar=False,
                catch=(ValueError, FloatingPointError, np.linalg.LinAlgError),
            )
 
            if not any(t.value is not None for t in study.trials):
                print(f"[WARN] {key} produced no valid trials. Skipping.", flush=True)
                continue
 
            # [CHG-3] v2026.10 kept prev_params whenever study.best_value > the RMSE stored under an OLDER protocol, i.e.
            # always after any change that raises the CV error. The warm-start trial is already inside this study and was
            # scored under the current protocol, so the study's best is never worse than the old params.
            chosen_params = study.best_params
 
        cv_mean, oof_vec = eval_subtarget_cv(
            lambda t, s: build_fn(chosen_params, t, s),
            sub_tgt, use_smooth=use_smooth, is_residual=is_res, drop_storms_fit=drop_s, return_oof=True,
        )
 
        best_configs[sub_tgt][base_name] = (build_fn, chosen_params, use_smooth, is_res, drop_s)
        oof_preds[sub_tgt][base_name] = oof_vec
        state["models"][key] = {"best_cv_rmse": round(cv_mean, 5), "best_params": chosen_params, "protocol": PROTOCOL}
        _persist()
        print(f"  {key:22s} | CV RMSE (pooled={POOLED_OBJECTIVE}): {cv_mean:.2f}", flush=True)
 
    for base_name, build_fn, use_smooth, is_res, drop_s in AUTO_MODELS_BY_TGT[sub_tgt]:
        key = f"{base_name}_{sub_tgt}"
        cv_m, oof_v = eval_subtarget_cv(
            lambda t, s: build_fn({}, t, s),
            sub_tgt, use_smooth=use_smooth, is_residual=is_res, drop_storms_fit=drop_s, return_oof=True,
        )
        best_configs[sub_tgt][base_name] = (build_fn, {}, use_smooth, is_res, drop_s)
        oof_preds[sub_tgt][base_name] = oof_v
        state["models"][key] = {"best_cv_rmse": round(cv_m, 5), "best_params": {}, "protocol": PROTOCOL}
        _persist()
        print(f"  {key:22s} | CV RMSE (pooled={POOLED_OBJECTIVE}): {cv_m:.2f} (Auto)", flush=True)
 
    y_sub = y_by_tgt[sub_tgt]
    w_sub = optimize_blend_weights(oof_preds[sub_tgt], y_sub, is_clean_oof, l2_penalty=22.0)
    blend_weights[sub_tgt] = w_sub
    oof_blends[sub_tgt] = sum(w_sub[n] * oof_preds[sub_tgt][n] for n in w_sub)
    sub_clean_rmse = root_mean_squared_error(y_sub[is_clean_oof], oof_blends[sub_tgt][is_clean_oof])
    print(f"--> {sub_tgt.upper()} Blend OOF RMSE (in-sample weights): {sub_clean_rmse:.2f}", flush=True)
    for n, w in sorted(w_sub.items(), key=lambda x: -x[1]):
        if w > 0.01:
            print(f"    {n:10s}: {w:.3f}")
    print()
 
# 1-parameter OOF reconciliation: alpha * (casual + registered) + (1 - alpha) * direct_rentals
y_total_oof = y_by_tgt["rentals"]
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
 
# [CHG-7] weights/alpha cross-fitted over days
total_oof_cf = crossfit_blend(oof_preds, y_by_tgt, dates_oof, is_clean_oof, l2_penalty=22.0)
total_oof_cf_int = np.rint(np.clip(total_oof_cf, 0, None))
cf_rmse_all = root_mean_squared_error(y_total_oof, total_oof_cf_int)
cf_rmse_clean = root_mean_squared_error(y_total_oof[is_clean_oof], total_oof_cf_int[is_clean_oof])
 
print("========================================================")
print(f"Protocol: {PROTOCOL}")
print(f"Path A (casual + registered) OOF RMSE : {split_clean_oof:.2f}")
print(f"Path B (direct rentals)      OOF RMSE : {direct_clean_oof:.2f}")
print(f"Optimal dual-path alpha (split weight): {alpha_split:.3f}")
print(f"PRIMARY: all validation rows, blend cross-fitted over days, rounded ints : {cf_rmse_all:.2f}")
print(f"         same rows, in-sample blend weights (optimistic)                 : {overall_oof:.2f}")
if not PIN_STORMS_TO_TRAIN:
    print(f"         storm-masked rows only (legacy 'Storm-Free', diagnostic)        : {clean_oof:.2f} in-sample / {cf_rmse_clean:.2f} cross-fitted")
print("========================================================")
 
# [CHG-8] OOF table for paired before/after tests (see compare_oof.py)
fold_lens = [len(va_f) for _, va_f, _ in folds]
fold_starts = np.concatenate([[0], np.cumsum(fold_lens)])
fold_id = np.concatenate([np.full(n, i) for i, n in enumerate(fold_lens)])
oof_table = pd.DataFrame({
    "repeat": fold_id // OUTER_SPLITS, "fold": fold_id, "date": dates_oof, "y": y_total_oof,
    "pred_in": total_oof_pred, "pred_cf": total_oof_cf,
})
p_oof = f"{PRED_DIR}/oof_{RUN_TAG}.csv"
oof_table.to_csv(p_oof, index=False)
print(f"Saved OOF table to: {p_oof}")
 
# [CHG-12] per-model OOF predictions: lets blend_lab.py try equal weights / pruning / calibration without re-fitting anything
fam_cols = {f"{n}_{t}": oof_preds[t][n] for t in ALL_TARGETS for n in oof_preds[t]}
fam_table = pd.DataFrame({
    "repeat": fold_id // OUTER_SPLITS, "fold": fold_id, "date": dates_oof,
    "y_casual": y_by_tgt["casual"], "y_registered": y_by_tgt["registered"], "y_rentals": y_by_tgt["rentals"],
    **fam_cols,
})
p_fam = f"{PRED_DIR}/oof_models_{RUN_TAG}.csv"
fam_table.to_csv(p_fam, index=False)
print(f"Saved per-model OOF table to: {p_fam}  (input for blend_lab.py)")
 
# [CHG-6] where does the error come from? (a handful of days usually carries a big share of the MSE)
tab = oof_table.copy()
tab["pred_int"] = total_oof_cf_int
tab["se"] = (tab["y"] - tab["pred_int"]) ** 2
per_day = tab.groupby("date").agg(y=("y", "first"), pred=("pred_int", "mean"), mse=("se", "mean"))
top = per_day.sort_values("mse", ascending=False).head(10)
print("Top-10 validation days by squared error (cross-fitted blend):")
for d_, r_ in top.iterrows():
    print(f"  {d_.date()}  actual={r_['y']:.0f}  pred={r_['pred']:.0f}  err={r_['y'] - r_['pred']:+.0f}")
print(f"  -> these 10 days carry {top['mse'].sum() / per_day['mse'].sum():.1%} of the squared error "
      f"({len(per_day)} distinct validation days)\n", flush=True)
 
state["ensemble"] = {
    "protocol": PROTOCOL,
    "primary_cf_rmse_all_rows": round(cf_rmse_all, 5),
    "insample_blend_rmse_all_rows": round(overall_oof, 5),
    "storm_masked_insample_rmse": round(clean_oof, 5),
    "split_oof_rmse_int": round(split_clean_oof, 5),
    "direct_oof_rmse_int": round(direct_clean_oof, 5),
    "alpha_split": round(alpha_split, 5),
    "casual_weights": {n: round(w, 5) for n, w in blend_weights["casual"].items() if w > 0.001},
    "registered_weights": {n: round(w, 5) for n, w in blend_weights["registered"].items() if w > 0.001},
    "rentals_weights": {n: round(w, 5) for n, w in blend_weights["rentals"].items() if w > 0.001},
}
_persist()
 
 
# [CHG-12] optional: use blend weights chosen offline with blend_lab.py in the final recipe (BLEND_WEIGHTS_FILE=w.json).
EXTERNAL_BLEND = bool(BLEND_WEIGHTS_FILE)
if EXTERNAL_BLEND:
    with open(BLEND_WEIGHTS_FILE, "r", encoding="utf-8") as f:
        ext = json.load(f)
    for t in ALL_TARGETS:
        unknown = set(ext["weights"][t]) - set(best_configs[t])
        if unknown:
            raise RuntimeError(f"{BLEND_WEIGHTS_FILE}: models not available for {t}: {sorted(unknown)}")
        tot = sum(ext["weights"][t].values())
        blend_weights[t] = {n: float(ext["weights"][t].get(n, 0.0)) / tot for n in best_configs[t]}
        oof_blends[t] = sum(blend_weights[t][n] * oof_preds[t][n] for n in blend_weights[t])
    alpha_split = float(ext["alpha"])
    total_oof_pred = alpha_split * (oof_blends["casual"] + oof_blends["registered"]) + (1.0 - alpha_split) * oof_blends["rentals"]
    total_oof_int = np.rint(np.clip(total_oof_pred, 0, None))
    used = {t: int(sum(w > 1e-4 for w in blend_weights[t].values())) for t in ALL_TARGETS}
    print(f"EXTERNAL BLEND from {BLEND_WEIGHTS_FILE} ('{ext.get('strategy', '?')}'): alpha={alpha_split:.3f}, models used {used}; "
          f"in-sample OOF RMSE of this rule (its weights were fitted on these rows): "
          f"{root_mean_squared_error(y_total_oof, total_oof_int):.2f}. The PRIMARY line above is still the SLSQP rule.", flush=True)
    print("CAUTION: external weights replace the validated default blend. Use them only if blend_lab marked that rule BETTER "
          "(interval below 0) on this run's OOF table; otherwise submit the default output.", flush=True)
 
 
# ------------------------------------------------------------------ 7. Submission recipe  [CHG-4] [CHG-9]
# 3x inner-shuffle averaged features + multi-seed full fit + 10x10-fold (100-bag) bagging, as in v2026.10,
# but as a function so that it can also be validated on held-out days (RECIPE_CHECK_FOLDS).
STOCHASTIC_PREFIXES = ("CAT", "LGB", "XGB", "MLP")  # SVR/KRR/SPLINE/GP ignore the seed: fit them once
 
 
def fit_predict_recipe(lab_df, unl_df, configs, weights, shuffles, seeds, bag_repeats):
    tr_list, te_list = [], []
    cols_by_tgt_full = None
    for s_in in shuffles:
        tr_s, te_s, cols_by_tgt_full = add_kernel_weather_neighbors(lab_df, unl_df, inner_splits=INNER_SPLITS, inner_seed=s_in)
        tr_list.append(tr_s)
        te_list.append(te_s)
 
    tr_full = tr_list[0].copy()
    te_full = te_list[0].copy()
    nb_all_cols = sorted({c for tgt in ALL_TARGETS for c in cols_by_tgt_full[tgt]} | {f"anchor_{t}" for t in ALL_TARGETS})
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
 
        for base_name, (build_fn, params, use_smooth, is_res, drop_s) in configs[sub_tgt].items():
            w = weights[sub_tgt][base_name]
            if w <= 1e-4:
                continue
            cols = get_cols(cols_by_tgt_full, sub_tgt, use_smooth)
            tr_use = tr_full_clean if drop_s else tr_full
            w_use = np.ones(len(tr_use), dtype=float) if drop_s else w_full
 
            # multi-seed Full-Train fit
            model_seeds = seeds if base_name.startswith(STOCHASTIC_PREFIXES) else seeds[:1]
            seed_pred = np.zeros(len(te_full), dtype=float)
            for seed in model_seeds:
                if is_res:
                    y_tr = tr_use[sub_tgt].to_numpy(float) - tr_use[anchor_col].to_numpy(float)
                    m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_use[cols], y_tr, w_use)
                    pred = np.clip(te_full[anchor_col].to_numpy(float) + m.predict(te_full[cols]), 0, None)
                else:
                    m = fit_with_weights(build_fn(params, sub_tgt, seed), tr_use[cols], tr_use[sub_tgt], w_use)
                    pred = np.clip(m.predict(te_full[cols]), 0, None)
                seed_pred += pred / len(model_seeds)
            sub_full_blend += w * seed_pred
 
            # 10 x bag_repeats-fold multi-seed bagging (100 bags in the submission recipe)
            bag_kf = RepeatedKFold(n_splits=10, n_repeats=bag_repeats, random_state=1010)
            n_bags = 10 * bag_repeats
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
    return full_by_tgt, bag_by_tgt
 
 
def combine_recipe(full_by_tgt, bag_by_tgt, w_full_share, alpha):
    p_tgt = {t: w_full_share * full_by_tgt[t] + (1.0 - w_full_share) * bag_by_tgt[t] for t in ALL_TARGETS}
    return alpha * (p_tgt["casual"] + p_tgt["registered"]) + (1.0 - alpha) * p_tgt["rentals"]
 
 
if RECIPE_CHECK_FOLDS > 0:
    print("---------------- RECIPE CHECK: submission recipe vs cheap CV recipe on the SAME validation days ----------------", flush=True)
    se_cheap = se_recipe = 0.0
    n_rows = 0
    n_chk = min(RECIPE_CHECK_FOLDS, len(folds))
    for fi in range(n_chk):
        tr_idx, va_idx = outer_idx[fi]
        f_c, b_c = fit_predict_recipe(
            lab.iloc[tr_idx], lab.iloc[va_idx], best_configs, blend_weights,
            shuffles=(1010, 2026, 7777), seeds=SEEDS[:5], bag_repeats=1 if QUICK else 2,
        )
        p_recipe = np.rint(np.clip(combine_recipe(f_c, b_c, 0.65, alpha_split), 0, None))
        sl = slice(fold_starts[fi], fold_starts[fi + 1])
        y_chk = y_total_oof[sl]
        se_cheap += float(np.sum((y_chk - total_oof_int[sl]) ** 2))
        se_recipe += float(np.sum((y_chk - p_recipe) ** 2))
        n_rows += len(y_chk)
    print(f"  folds={n_chk} rows={n_rows}  cheap-CV recipe RMSE={np.sqrt(se_cheap / n_rows):.2f}  "
          f"submission recipe RMSE={np.sqrt(se_recipe / n_rows):.2f}   (same in-sample blend weights; a few folds = noisy, "
          f"this only catches gross regressions)\n", flush=True)
 
if BUILD_SUBMISSION:
    full_by_tgt, bag_by_tgt = fit_predict_recipe(
        lab, unl, best_configs, blend_weights,
        shuffles=(1010, 2026, 7777), seeds=SEEDS, bag_repeats=1 if QUICK else 10,
    )
 
    oof_tag = "ext" if EXTERNAL_BLEND else int(round(cf_rmse_all))
 
    def _make_sub(w_full_share):
        raw = combine_recipe(full_by_tgt, bag_by_tgt, w_full_share, alpha_split)
        tmp = unl[["row_id"]].copy()
        tmp["rentals"] = np.rint(np.clip(raw, 0, None)).astype(int)
        sub = test[["row_id"]].merge(tmp, on="row_id", how="left")
        assert sub["rentals"].notna().all() and len(sub) == len(test)
        sub["rentals"] = sub["rentals"].astype(int)
        return sub
 
    sub_65 = _make_sub(0.65)
    p_65 = f"{PRED_DIR}/submission_{RUN_TAG}_oof_{oof_tag}.csv"
    sub_65.to_csv(p_65, index=False)
    print(f"\nSaved {RUN_TAG} (65% full / 35% 100-bag) submission to: {p_65}")
    print(sub_65.head())
 
    sub_50 = _make_sub(0.50)
    p_50 = f"{PRED_DIR}/submission_{RUN_TAG}_bag50_50.csv"
    sub_50.to_csv(p_50, index=False)
    print(f"Saved {RUN_TAG} (50% full / 50% 100-bag) submission to: {p_50}")
 
    # [CHG-10] Off by default: the old v7 file is picked by glob + mtime (not reproducible), the blend was never validated, and
    # on the leaderboard it landed between its two parents (398.2 vs 396.7 / 400.6), i.e. no diversification gain.
    if WRITE_LEGACY_BLEND:
        v7_cands = glob.glob(f"{PRED_DIR}/submission_v2026_7_oof_*.csv") + glob.glob(f"{PATH}/submission_v2026_7_oof_*.csv")
        if v7_cands:
            p_v7 = max(v7_cands, key=os.path.getmtime)
            v7_vals = pd.read_csv(p_v7).set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
            v_new = sub_65.set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
            champ = pd.DataFrame({
                "row_id": test["row_id"].to_numpy(),
                "rentals": np.rint(np.clip(0.50 * v_new + 0.50 * v7_vals, 0, None)).astype(int),
            })
            pchamp = f"{PRED_DIR}/submission_{RUN_TAG}_plus_v2026_7.csv"
            champ.to_csv(pchamp, index=False)
            print(f"Saved 50/50 legacy blend to: {pchamp} (MAD={np.mean(np.abs(v_new - v7_vals)):.1f})")
 
# keep the exact params that produced this run next to its outputs (the JSON warm-start makes runs history-dependent)
if os.path.exists(STATE_FILE):
    shutil.copy(STATE_FILE, f"{PRED_DIR}/state_{RUN_TAG}.json")
 