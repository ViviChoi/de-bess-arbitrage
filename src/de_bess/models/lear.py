"""Clean-room MIT implementation of the LEAR day-ahead price model (Lago et al., 2021).

Implements the mathematical specification described in:
  Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021).
  "Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms,
   best practices and an open-access benchmark." Applied Energy, 293, 116983.
  https://doi.org/10.1016/j.apenergy.2021.116983

No third-party toolbox source code is copied; built directly on NumPy, pandas, and scikit-learn.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC, lasso_path
from sklearn.model_selection import TimeSeriesSplit

# Normal-consistent MAD scaling constant: 1 / Phi^{-1}(0.75)
_MAD_CONSISTENCY_FACTOR = 1.482602218505602
_PRICE_LAGS_DAYS = (1, 2, 3, 7)
_EXOG_LAGS_DAYS = (1, 7, 0)
_HOURS_PER_DAY = 24
_N_WEEKDAY_DUMMIES = 7
_MIN_EXPANDING_WINDOW_DAYS = 21

# Canonical 3-variant LEAR specification for DE-LU physical ablation
LEAR_MODEL_SPECS: dict[str, dict[str, object]] = {
    "lear_vanilla": {
        "window_config_key": "lear_vanilla_days",
        "exog_cols": ("load_forecast_mw", "ren_total_mw"),
    },
    "lear_short": {
        "window_config_key": "lear_short_days",
        "exog_cols": ("load_forecast_mw", "solar_mw", "wind_total_mw"),
    },
    "lear_long": {
        "window_config_key": "lear_long_days",
        "exog_cols": ("load_forecast_mw", "solar_mw", "wind_total_mw"),
    },
}


class AsinhMedianScaler:
    """Variance-stabilizing median-MAD + arcsinh scaler fit strictly on training data."""

    def __init__(self, eps: float = 1e-12, clip_sinh: float = 20.0) -> None:
        self.eps = eps
        self.clip_sinh = clip_sinh
        self.median_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> AsinhMedianScaler:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        med = np.median(arr, axis=0)
        mad = _MAD_CONSISTENCY_FACTOR * np.median(np.abs(arr - med), axis=0)
        std = np.std(arr, axis=0)
        scale = np.where(mad > self.eps, mad, np.where(std > self.eps, std, 1.0))
        self.median_ = med
        self.scale_ = scale
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("AsinhMedianScaler must be fitted before transform().")
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.median_.shape[0]:
            raise ValueError(
                f"Expected shape (n, {self.median_.shape[0]}), got {arr.shape}"
            )
        return np.arcsinh((arr - self.median_) / self.scale_)

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("AsinhMedianScaler must be fitted before inverse_transform().")
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.median_.shape[0]:
            raise ValueError(
                f"Expected shape (n, {self.median_.shape[0]}), got {arr.shape}"
            )
        clipped = np.clip(arr, -self.clip_sinh, self.clip_sinh)
        return np.sinh(clipped) * self.scale_ + self.median_


def _to_daily_matrix(
    df: pd.DataFrame,
    cols: Sequence[str],
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Pivot an hourly DataFrame (24 rows per calendar day) into shape ``(n_days, len(cols), 24)``."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input DataFrame must have a DatetimeIndex.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if df[list(cols)].isna().any().any():
        raise ValueError("Input DataFrame contains NaN values in required columns.")

    ordered = df.sort_index()
    if ordered.index.duplicated().any():
        raise ValueError("Input DataFrame contains duplicate timestamps.")
    if ordered.index.tz is not None:
        wall_index = ordered.index.tz_localize(None)
    else:
        wall_index = ordered.index

    day_starts = wall_index.normalize()
    hours = wall_index.hour.to_numpy()
    counts = pd.Series(1, index=day_starts).groupby(level=0).size()
    if (counts != _HOURS_PER_DAY).any():
        bad_days = counts[counts != _HOURS_PER_DAY].index[:3].tolist()
        raise ValueError(
            f"Every calendar day must have exactly 24 hourly rows; bad days sample: {bad_days}"
        )
    if len(ordered) % _HOURS_PER_DAY != 0:
        raise ValueError("Row count must be a multiple of 24.")

    n_days = len(ordered) // _HOURS_PER_DAY
    expected_hours = np.tile(np.arange(_HOURS_PER_DAY), n_days)
    if not np.array_equal(hours, expected_hours):
        raise ValueError("Hourly rows within each day must be ordered 0..23.")

    unique_days = pd.DatetimeIndex(day_starts[:: _HOURS_PER_DAY])
    if n_days > 1:
        day_diffs = unique_days.to_series().diff().dropna()
        if (day_diffs != pd.Timedelta(days=1)).any():
            raise ValueError("Calendar days must be contiguous with 1-day spacing.")

    raw = ordered.loc[:, list(cols)].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Input DataFrame contains non-finite values in required columns.")
    # Reshape to (n_days, 24, n_cols) then transpose to (n_days, n_cols, 24)
    cube = raw.reshape(n_days, _HOURS_PER_DAY, len(cols)).transpose(0, 2, 1)
    return unique_days, cube


def build_lear_design(
    df: pd.DataFrame,
    price_col: str,
    exog_cols: Sequence[str],
    target_dates: Sequence[pd.Timestamp],
    include_target: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Construct Lago et al. (2021) LEAR lag matrix for *target_dates*.

    Feature layout per target day ``d``:
      - 24h prices at lags ``d-1, d-2, d-3, d-7`` (96 columns; strictly causal)
      - Each exogenous column at lags ``d-1, d-7, d`` across 24h (72 * n_exog columns)
      - 7 day-of-week indicator columns (Monday=0 .. Sunday=6)
    """
    cols = [price_col, *exog_cols]
    days, cube = _to_daily_matrix(df, cols)
    day_to_pos = {d: i for i, d in enumerate(days)}

    norm_targets = pd.DatetimeIndex(
        [
            t.tz_localize(None).normalize() if getattr(t, "tzinfo", None) is not None else pd.Timestamp(t).normalize()
            for t in target_dates
        ]
    )
    n_samples = len(norm_targets)
    n_exog = len(exog_cols)
    n_features = _HOURS_PER_DAY * len(_PRICE_LAGS_DAYS) + _HOURS_PER_DAY * len(_EXOG_LAGS_DAYS) * n_exog + _N_WEEKDAY_DUMMIES

    positions = np.empty(n_samples, dtype=np.int64)
    for i, d in enumerate(norm_targets):
        if d not in day_to_pos:
            raise KeyError(f"Target date {d.date()} missing from input DataFrame.")
        pos = day_to_pos[d]
        if pos < 7:
            raise ValueError(f"Target date {d.date()} lacks required 7-day lag history.")
        positions[i] = pos

    blocks: list[np.ndarray] = []
    # 1. Price lags (channel 0): D-1, D-2, D-3, D-7 across all 24 hours
    for lag in _PRICE_LAGS_DAYS:
        blocks.append(cube[positions - lag, 0, :])

    # 2. Exogenous lags (channels 1..n_exog): D-1, D-7, D across all 24 hours
    for lag in _EXOG_LAGS_DAYS:
        for ch in range(1, n_exog + 1):
            blocks.append(cube[positions - lag, ch, :])

    # 3. Weekday one-hot indicators (last 7 columns; left unscaled)
    dow = norm_targets.day_of_week.to_numpy()
    dummies = np.zeros((n_samples, _N_WEEKDAY_DUMMIES), dtype=np.float64)
    dummies[np.arange(n_samples), dow] = 1.0
    blocks.append(dummies)

    x_mat = np.concatenate(blocks, axis=1)
    assert x_mat.shape == (n_samples, n_features)

    if not include_target:
        return x_mat, None
    y_mat = cube[positions, 0, :].copy()
    return x_mat, y_mat


class LEARModel:
    """24-hour independent Lasso-estimated autoregressive model with exogenous inputs.

    Expects 24h-aligned / DST-normalized hourly DataFrames where every calendar day
    contains strictly 24 consecutive rows (hours ``0..23``).
    """

    def __init__(
        self,
        calibration_window: int = 721,
        criterion: str = "aic",
        max_iter: int = 2500,
        allow_expanding: bool = False,
    ) -> None:
        if calibration_window <= 14:
            raise ValueError("calibration_window must exceed 14 days.")
        if criterion not in {"aic", "bic"}:
            raise ValueError(f"criterion must be 'aic' or 'bic', got {criterion!r}")
        self.calibration_window = int(calibration_window)
        self.criterion = criterion
        self.max_iter = int(max_iter)
        self.allow_expanding = bool(allow_expanding)
        self.x_scaler_ = AsinhMedianScaler()
        self.y_scaler_ = AsinhMedianScaler()
        self.active_mask_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.models_: list[Lasso | LassoLarsIC] = []

    @staticmethod
    def expected_n_features(n_exog: int) -> int:
        return _HOURS_PER_DAY * len(_PRICE_LAGS_DAYS) + _HOURS_PER_DAY * len(_EXOG_LAGS_DAYS) * n_exog + _N_WEEKDAY_DUMMIES

    @staticmethod
    def _constant_model(value: float) -> Lasso:
        dummy = Lasso(alpha=1.0, max_iter=10)
        dummy.coef_ = np.zeros(0, dtype=np.float64)
        dummy.intercept_ = float(value)
        return dummy

    def _prepare_cv_folds(
        self,
        x_raw: np.ndarray,
        y_raw: np.ndarray,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None, np.ndarray, AsinhMedianScaler, np.ndarray]]:
        """Precompute leak-free per-fold scaled matrices once per day for all 24 hours."""
        n_samples = x_raw.shape[0]
        n_splits = min(5, max(2, n_samples // 5))
        splitter = TimeSeriesSplit(n_splits=n_splits)
        folds: list[tuple[np.ndarray | None, np.ndarray | None, np.ndarray, AsinhMedianScaler, np.ndarray]] = []
        for tr_idx, va_idx in splitter.split(x_raw):
            if len(tr_idx) < 2 or len(va_idx) < 1:
                continue
            x_tr_raw, x_va_raw = x_raw[tr_idx], x_raw[va_idx]
            y_tr_raw = y_raw[tr_idx]
            y_va_raw = y_raw[va_idx]

            fx = AsinhMedianScaler()
            fy = AsinhMedianScaler()
            x_tr = x_tr_raw.copy()
            x_va = x_va_raw.copy()
            x_tr[:, :-_N_WEEKDAY_DUMMIES] = fx.fit_transform(x_tr_raw[:, :-_N_WEEKDAY_DUMMIES])
            x_va[:, :-_N_WEEKDAY_DUMMIES] = fx.transform(x_va_raw[:, :-_N_WEEKDAY_DUMMIES])
            y_tr = fy.fit_transform(y_tr_raw)

            active_f = np.std(x_tr, axis=0) > 1e-12
            if not np.any(active_f):
                folds.append((None, None, y_tr, fy, y_va_raw))
                continue
            x_tr_a = x_tr[:, active_f]
            x_va_a = x_va[:, active_f]
            x_mean = np.mean(x_tr_a, axis=0)
            x_tr_c = np.asfortranarray(x_tr_a - x_mean)
            x_va_c = x_va_a - x_mean
            folds.append((x_tr_c, x_va_c, y_tr, fy, y_va_raw))
        return folds

    def _select_alpha_from_folds(
        self,
        folds: list[tuple[np.ndarray | None, np.ndarray | None, np.ndarray, AsinhMedianScaler, np.ndarray]],
        hour_idx: int,
        alpha_grid: np.ndarray,
    ) -> float:
        """Select Lasso alpha for one hour using precomputed leak-free CV folds and ``lasso_path``."""
        if not folds:
            return 0.05
        fold_mse = np.zeros(len(alpha_grid), dtype=np.float64)
        valid_folds = 0
        for x_tr_c, x_va_c, y_tr, fy, y_va_raw in folds:
            y_tr_h = y_tr[:, hour_idx]
            y_va_h = y_va_raw[:, hour_idx]
            assert fy.scale_ is not None and fy.median_ is not None
            scale_h = float(fy.scale_[hour_idx])
            med_h = float(fy.median_[hour_idx])
            y_mean = float(np.mean(y_tr_h))
            if x_tr_c is None or x_va_c is None or np.std(y_tr_h) <= 1e-12:
                pred_const = np.sinh(np.clip(y_mean, -fy.clip_sinh, fy.clip_sinh)) * scale_h + med_h
                fold_mse += float(np.mean((y_va_h - pred_const) ** 2))
                valid_folds += 1
                continue
            _, coefs, _ = lasso_path(
                x_tr_c,
                y_tr_h - y_mean,
                alphas=alpha_grid,
                max_iter=min(self.max_iter, 1000),
                tol=1e-3,
            )
            preds_sc = x_va_c @ coefs + y_mean
            preds_orig = np.sinh(np.clip(preds_sc, -fy.clip_sinh, fy.clip_sinh)) * scale_h + med_h
            fold_mse += np.mean((y_va_h[:, None] - preds_orig) ** 2, axis=0)
            valid_folds += 1
        if valid_folds == 0:
            return 0.05
        return float(alpha_grid[int(np.argmin(fold_mse / valid_folds))])

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> LEARModel:
        x_arr = np.asarray(x_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64)
        if x_arr.ndim != 2 or y_arr.ndim != 2 or y_arr.shape[1] != _HOURS_PER_DAY:
            raise ValueError(f"Invalid shapes: X={x_arr.shape}, Y={y_arr.shape}")
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and Y must have the same number of rows.")
        if x_arr.shape[1] <= _N_WEEKDAY_DUMMIES:
            raise ValueError("X must contain continuous features plus 7 weekday dummies.")

        self.n_features_in_ = int(x_arr.shape[1])
        x_scaled = x_arr.copy()
        x_scaled[:, :-_N_WEEKDAY_DUMMIES] = self.x_scaler_.fit_transform(
            x_arr[:, :-_N_WEEKDAY_DUMMIES]
        )
        y_scaled = self.y_scaler_.fit_transform(y_arr)

        # Exclude strictly constant columns (e.g., nighttime solar or absent weekdays)
        active = np.std(x_scaled, axis=0) > 1e-12
        self.active_mask_ = active
        x_active = x_scaled[:, active]
        use_lars_ic = x_active.shape[0] > x_active.shape[1] + 1

        cv_folds = None if use_lars_ic else self._prepare_cv_folds(x_arr, y_arr)
        alpha_grid = np.geomspace(2.0, 5e-3, 16)

        self.models_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for h in range(_HOURS_PER_DAY):
                y_h = y_scaled[:, h]
                if x_active.shape[1] == 0 or np.std(y_h) <= 1e-12:
                    self.models_.append(self._constant_model(float(np.mean(y_h))))
                    continue
                if use_lars_ic:
                    # Exact LARS Lasso solution at AIC/BIC optimum (avoids redundant coordinate-descent refit)
                    lars = LassoLarsIC(criterion=self.criterion, max_iter=self.max_iter)
                    lars.fit(x_active, y_h)
                    alpha = float(lars.alpha_)
                    if np.isposinf(alpha) or not np.isfinite(alpha):
                        self.models_.append(self._constant_model(float(np.mean(y_h))))
                        continue
                    self.models_.append(lars)
                else:
                    # High-dimensional regime (p >= n, e.g. 84-day lear_short):
                    # scikit-learn >= 1.2 cannot estimate OLS noise_variance in LassoLarsIC.
                    # Fit scalers & active masks strictly inside each causal TimeSeriesSplit fold.
                    assert cv_folds is not None
                    alpha = self._select_alpha_from_folds(cv_folds, h, alpha_grid)
                    est = Lasso(alpha=alpha, max_iter=min(self.max_iter, 1000), tol=1e-3)
                    est.fit(x_active, y_h)
                    self.models_.append(est)

        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        if self.active_mask_ is None or self.n_features_in_ is None or len(self.models_) != _HOURS_PER_DAY:
            raise RuntimeError("LEARModel must be fitted before predict().")
        x_arr = np.asarray(x_test, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        elif x_arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array, got shape {x_arr.shape}")
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {x_arr.shape[1]}")
        x_scaled = x_arr.copy()
        x_scaled[:, :-_N_WEEKDAY_DUMMIES] = self.x_scaler_.transform(
            x_arr[:, :-_N_WEEKDAY_DUMMIES]
        )
        x_active = x_scaled[:, self.active_mask_]

        y_scaled_pred = np.zeros((x_arr.shape[0], _HOURS_PER_DAY), dtype=np.float64)
        for h, est in enumerate(self.models_):
            if x_active.shape[1] == 0 or est.coef_.size == 0:
                y_scaled_pred[:, h] = est.intercept_
            else:
                y_scaled_pred[:, h] = est.predict(x_active)
        return self.y_scaler_.inverse_transform(y_scaled_pred)

    def forecast_next_day(
        self,
        df: pd.DataFrame,
        next_day: pd.Timestamp,
        price_col: str = "Price",
        exog_cols: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Fit strictly on the trailing ``calibration_window`` days before *next_day* and forecast 24h.

        Target day's realized price is NEVER accessed when constructing training or test features.
        """
        exog = list(exog_cols) if exog_cols is not None else [c for c in df.columns if c != price_col]
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("df must have a DatetimeIndex.")

        target_day = (
            next_day.tz_localize(None).normalize()
            if getattr(next_day, "tzinfo", None) is not None
            else pd.Timestamp(next_day).normalize()
        )
        idx_naive = df.index.tz_localize(None) if df.index.tz is not None else df.index
        work = df.copy()
        work.index = idx_naive
        work = work.sort_index()

        # Strictly prior history for calibration (zero day-D prices ever enter train_slice)
        train_end = target_day - pd.Timedelta(hours=1)
        first_day = idx_naive.min().normalize()
        available_prior_days = int((target_day - first_day).days)
        if self.allow_expanding:
            eff_window = min(self.calibration_window, available_prior_days)
            if eff_window < _MIN_EXPANDING_WINDOW_DAYS:
                raise ValueError(
                    f"Target date {target_day.date()} has only {available_prior_days} prior days; "
                    f"minimum expanding window is {_MIN_EXPANDING_WINDOW_DAYS}."
                )
        else:
            eff_window = self.calibration_window

        train_start = target_day - pd.Timedelta(days=eff_window)
        train_slice = work.loc[train_start:train_end, [price_col, *exog]]
        if len(train_slice) != eff_window * _HOURS_PER_DAY:
            raise ValueError(
                f"Expected {eff_window * _HOURS_PER_DAY} hourly rows ending "
                f"{train_end}, got {len(train_slice)}."
            )

        train_days = pd.date_range(
            train_start + pd.Timedelta(days=7),
            target_day - pd.Timedelta(days=1),
            freq="D",
        )
        x_train, y_train = build_lear_design(
            train_slice, price_col=price_col, exog_cols=exog, target_dates=train_days, include_target=True
        )
        assert y_train is not None

        # Test slice uses lagging days D-14..D-1 (all cols) plus day-D exogenous ONLY (price masked to 0)
        test_start = target_day - pd.Timedelta(days=14)
        test_end = target_day + pd.Timedelta(hours=23)
        test_slice = work.loc[test_start:test_end, [price_col, *exog]].copy()
        test_slice.loc[target_day:test_end, price_col] = 0.0
        x_test, _ = build_lear_design(
            test_slice, price_col=price_col, exog_cols=exog, target_dates=[target_day], include_target=False
        )

        self.fit(x_train, y_train)
        pred = self.predict(x_test)
        return pred[0]


def _build_design_from_cube(
    cube: np.ndarray,
    dows: np.ndarray,
    positions: np.ndarray,
    n_exog: int,
    include_target: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Construct exact LEAR lag matrix directly from precomputed ``(n_days, 1+n_exog, 24)`` cube."""
    n_samples = len(positions)
    blocks: list[np.ndarray] = []
    for lag in _PRICE_LAGS_DAYS:
        blocks.append(cube[positions - lag, 0, :])
    for lag in _EXOG_LAGS_DAYS:
        for ch in range(1, n_exog + 1):
            blocks.append(cube[positions - lag, ch, :])
    dummies = np.zeros((n_samples, _N_WEEKDAY_DUMMIES), dtype=np.float64)
    dummies[np.arange(n_samples), dows[positions]] = 1.0
    blocks.append(dummies)
    x_mat = np.concatenate(blocks, axis=1)
    if not include_target:
        return x_mat, None
    return x_mat, cube[positions, 0, :].copy()


def _init_lear_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _fit_predict_single_day(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, str, int],
) -> tuple[int, np.ndarray]:
    x_train, y_train, x_test, target_pos_arr, calibration_window, criterion, max_iter = args
    model = LEARModel(
        calibration_window=calibration_window,
        criterion=criterion,
        max_iter=max_iter,
    )
    model.fit(x_train, y_train)
    return int(target_pos_arr[0]), model.predict(x_test)[0]


def forecast_lear_rolling(
    panel: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    model_name: str,
    calibration_window: int,
    price_col: str = "price_da_eur_mwh",
    exog_cols: Sequence[str] | None = None,
    criterion: str = "aic",
    max_iter: int = 2500,
    allow_expanding: bool = False,
    max_workers: int = 1,
) -> pd.DataFrame:
    """Run deterministic rolling daily LEAR forecasts with zero target-day price access."""
    if exog_cols is None:
        if model_name not in LEAR_MODEL_SPECS:
            raise KeyError(f"Unknown LEAR model name {model_name!r}; pass exog_cols explicitly.")
        exog = list(LEAR_MODEL_SPECS[model_name]["exog_cols"])  # type: ignore[arg-type]
    else:
        exog = list(exog_cols)

    if isinstance(panel.index, pd.DatetimeIndex):
        work = panel
    elif "timestamp_de" in panel.columns:
        work = panel.set_index("timestamp_de")
    else:
        raise ValueError("panel must have a DatetimeIndex or a 'timestamp_de' column.")

    days, cube = _to_daily_matrix(work, [price_col, *exog])
    dows = days.day_of_week.to_numpy(dtype=np.int64)
    day_to_pos = {d: i for i, d in enumerate(days)}
    n_exog = len(exog)

    norm_targets = pd.DatetimeIndex(
        [
            t.tz_localize(None).normalize() if getattr(t, "tzinfo", None) is not None else pd.Timestamp(t).normalize()
            for t in target_dates
        ]
    )

    tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, str, int]] = []
    for target_day in norm_targets:
        if target_day not in day_to_pos:
            raise KeyError(f"Target date {target_day.date()} missing from panel.")
        pos = day_to_pos[target_day]
        if allow_expanding:
            eff_window = min(calibration_window, pos)
            if eff_window < _MIN_EXPANDING_WINDOW_DAYS:
                raise ValueError(
                    f"Target date {target_day.date()} has only {pos} prior days; "
                    f"minimum expanding window is {_MIN_EXPANDING_WINDOW_DAYS}."
                )
        else:
            eff_window = calibration_window
            if pos < eff_window:
                raise ValueError(
                    f"Target date {target_day.date()} has only {pos} prior days; "
                    f"exact calibration_window={eff_window} required."
                )

        train_positions = np.arange(pos - eff_window + 7, pos, dtype=np.int64)
        x_train, y_train = _build_design_from_cube(cube, dows, train_positions, n_exog, include_target=True)
        assert y_train is not None
        # include_target=False guarantees cube[pos, 0, :] is NEVER read for x_test
        x_test, _ = _build_design_from_cube(
            cube, dows, np.array([pos], dtype=np.int64), n_exog, include_target=False
        )
        tasks.append((x_train, y_train, x_test, np.array([pos], dtype=np.int64), calibration_window, criterion, max_iter))

    if max_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_lear_worker) as pool:
            results = list(pool.map(_fit_predict_single_day, tasks))
    else:
        results = [_fit_predict_single_day(task) for task in tasks]

    results_map = dict(results)
    rows: list[pd.DataFrame] = []
    for target_day in norm_targets:
        pos = day_to_pos[target_day]
        hrs = pd.date_range(target_day, periods=_HOURS_PER_DAY, freq="h")
        rows.append(pd.DataFrame({"timestamp_de": hrs, model_name: results_map[pos]}))
    return pd.concat(rows, ignore_index=True)
