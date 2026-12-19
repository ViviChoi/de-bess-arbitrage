"""Clean-room MIT implementation of the LEAR day-ahead price model (Lago et al., 2021).

Implements the mathematical specification described in:
  Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021).
  "Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms,
   best practices and an open-access benchmark." Applied Energy, 293, 116983.
  https://doi.org/10.1016/j.apenergy.2021.116983

No third-party toolbox source code is copied; built directly on NumPy, pandas, and scikit-learn.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC
from sklearn.model_selection import TimeSeriesSplit

# Normal-consistent MAD scaling constant: 1 / Phi^{-1}(0.75)
_MAD_CONSISTENCY_FACTOR = 1.482602218505602
_PRICE_LAGS_DAYS = (1, 2, 3, 7)
_EXOG_LAGS_DAYS = (1, 7, 0)
_HOURS_PER_DAY = 24
_N_WEEKDAY_DUMMIES = 7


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
    ) -> None:
        if calibration_window <= 14:
            raise ValueError("calibration_window must exceed 14 days.")
        if criterion not in {"aic", "bic"}:
            raise ValueError(f"criterion must be 'aic' or 'bic', got {criterion!r}")
        self.calibration_window = int(calibration_window)
        self.criterion = criterion
        self.max_iter = int(max_iter)
        self.x_scaler_ = AsinhMedianScaler()
        self.y_scaler_ = AsinhMedianScaler()
        self.active_mask_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.models_: list[Lasso] = []

    @staticmethod
    def expected_n_features(n_exog: int) -> int:
        return _HOURS_PER_DAY * len(_PRICE_LAGS_DAYS) + _HOURS_PER_DAY * len(_EXOG_LAGS_DAYS) * n_exog + _N_WEEKDAY_DUMMIES

    @staticmethod
    def _constant_model(value: float) -> Lasso:
        dummy = Lasso(alpha=1.0, max_iter=10)
        dummy.coef_ = np.zeros(0, dtype=np.float64)
        dummy.intercept_ = float(value)
        return dummy

    def _select_alpha_leak_free_cv(
        self,
        x_raw: np.ndarray,
        y_col_raw: np.ndarray,
    ) -> float:
        """Select Lasso alpha via TimeSeriesSplit with per-fold scaler & active-mask fitting."""
        n_samples = x_raw.shape[0]
        n_splits = min(5, max(2, n_samples // 5))
        splitter = TimeSeriesSplit(n_splits=n_splits)
        alpha_grid = np.geomspace(2.0, 1e-3, 20)
        fold_mse = np.zeros(len(alpha_grid), dtype=np.float64)
        valid_folds = 0

        for tr_idx, va_idx in splitter.split(x_raw):
            if len(tr_idx) < 2 or len(va_idx) < 1:
                continue
            x_tr_raw, x_va_raw = x_raw[tr_idx], x_raw[va_idx]
            y_tr_raw = y_col_raw[tr_idx].reshape(-1, 1)
            y_va_raw = y_col_raw[va_idx]

            fx = AsinhMedianScaler()
            fy = AsinhMedianScaler()
            x_tr = x_tr_raw.copy()
            x_va = x_va_raw.copy()
            x_tr[:, :-_N_WEEKDAY_DUMMIES] = fx.fit_transform(x_tr_raw[:, :-_N_WEEKDAY_DUMMIES])
            x_va[:, :-_N_WEEKDAY_DUMMIES] = fx.transform(x_va_raw[:, :-_N_WEEKDAY_DUMMIES])
            y_tr = fy.fit_transform(y_tr_raw)[:, 0]

            active_f = np.std(x_tr, axis=0) > 1e-12
            if not np.any(active_f) or np.std(y_tr) <= 1e-12:
                pred_const = fy.inverse_transform(np.full((len(va_idx), 1), float(np.mean(y_tr))))[:, 0]
                fold_mse += float(np.mean((y_va_raw - pred_const) ** 2))
                valid_folds += 1
                continue

            x_tr_a = x_tr[:, active_f]
            x_va_a = x_va[:, active_f]
            est = Lasso(alpha=float(alpha_grid[0]), max_iter=self.max_iter, warm_start=True)
            for idx, alpha in enumerate(alpha_grid):
                est.set_params(alpha=float(alpha))
                est.fit(x_tr_a, y_tr)
                pred_scaled = est.predict(x_va_a).reshape(-1, 1)
                pred_orig = fy.inverse_transform(pred_scaled)[:, 0]
                fold_mse[idx] += float(np.mean((y_va_raw - pred_orig) ** 2))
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

        self.models_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for h in range(_HOURS_PER_DAY):
                y_h = y_scaled[:, h]
                if x_active.shape[1] == 0 or np.std(y_h) <= 1e-12:
                    self.models_.append(self._constant_model(float(np.mean(y_h))))
                    continue
                if use_lars_ic:
                    lars = LassoLarsIC(criterion=self.criterion, max_iter=self.max_iter)
                    lars.fit(x_active, y_h)
                    alpha = float(lars.alpha_)
                    if np.isposinf(alpha):
                        self.models_.append(self._constant_model(float(np.mean(y_h))))
                        continue
                    if not np.isfinite(alpha) or alpha <= 0.0:
                        alpha = 1e-6
                else:
                    # High-dimensional regime (p >= n, e.g. 84-day lear_short):
                    # scikit-learn >= 1.2 cannot estimate OLS noise_variance in LassoLarsIC.
                    # Fit scalers & active masks strictly inside each causal TimeSeriesSplit fold.
                    alpha = self._select_alpha_leak_free_cv(x_arr, y_arr[:, h])
                est = Lasso(alpha=alpha, max_iter=self.max_iter)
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
        train_start = target_day - pd.Timedelta(days=self.calibration_window)
        train_slice = work.loc[train_start:train_end, [price_col, *exog]]
        if len(train_slice) != self.calibration_window * _HOURS_PER_DAY:
            raise ValueError(
                f"Expected {self.calibration_window * _HOURS_PER_DAY} hourly rows ending "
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
