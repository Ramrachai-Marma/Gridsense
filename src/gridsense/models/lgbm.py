"""LightGBM quantile regression, one global model per quantile (spec Section 11.3).

- objective ``quantile`` with ``alpha`` = the quantile; start parameters from ``model.lgbm_params``
- early stopping on a time-ordered validation split: the last ``model.validation_days`` (28)
  delivery days of the training window; then (``model.refit_full_window``) a refit on the whole
  window with the best number of trees, so the newest days are not left out of the final model
- conformal calibration of the tail quantiles (``model.conformal_calibration``): the
  early-stopped model (trained without the validation days) predicts the validation days; the
  empirical q-quantile of ``y - pred_q`` there is added to every later p10/p90 prediction, so
  that q of the actuals fall below it (split-conformal / CQR, per tail). p50 is not shifted.
- predictions of several quantiles are sorted per slot, so p10 <= p50 <= p90 (no crossing)

The model reads its inputs from a feature table (:func:`build_feature_table`) in which every
row was built as of its own day's cutoff. Training rows are only days whose target is in the
``history`` handed over by the backtest engine (prices public at the cutoff).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from gridsense.config import settings
from gridsense.features.build import FEATURE_COLUMNS, LeakageError
from gridsense.timeutils import forecast_cutoff

QUANTILE_COLUMNS = {0.1: "p10", 0.5: "p50", 0.9: "p90"}


@dataclass
class LGBMQuantileModel:
    """Global LightGBM model(s) for the requested quantiles."""

    features: pd.DataFrame  # feature table: ts_utc, delivery_date, input_max_time_utc, features
    quantiles: tuple[float, ...] = (0.5,)
    name: str = "lgbm_p50"
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    params: dict[str, Any] = field(default_factory=lambda: dict(settings.model.lgbm_params))
    validation_days: int = field(default_factory=lambda: settings.model.validation_days)
    early_stopping_rounds: int = field(default_factory=lambda: settings.model.early_stopping_rounds)
    refit_full_window: bool = field(default_factory=lambda: settings.model.refit_full_window)
    conformal_calibration: bool = field(
        default_factory=lambda: settings.model.conformal_calibration
    )
    models: dict[float, lgb.LGBMRegressor] = field(default_factory=dict, init=False)
    best_iterations: dict[float, int] = field(default_factory=dict, init=False)
    offsets: dict[float, float] = field(default_factory=dict, init=False)
    last_fit_info: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        unknown = set(self.quantiles) - set(QUANTILE_COLUMNS)
        if unknown:
            raise ValueError(f"unsupported quantiles {sorted(unknown)}")
        self._table = self.features.set_index("ts_utc").sort_index()

    # ------------------------------------------------------------------ training
    def training_rows(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """Feature rows with a known target, verified to be built before the cutoff of D."""
        rows = self._table.join(history["y"], how="inner").dropna(subset=["y"])
        rows = rows.loc[rows["delivery_date"] < target_day]
        cutoff = pd.Timestamp(forecast_cutoff(target_day))
        late = rows["input_max_time_utc"].notna() & (rows["input_max_time_utc"] > cutoff)
        if late.any() or (rows["as_of_utc"] > cutoff).any():
            raise LeakageError(f"training rows for {target_day} use data after its cutoff")
        return rows

    def _regressor(self, alpha: float, **overrides: Any) -> lgb.LGBMRegressor:
        params = {**self.params, **overrides}
        return lgb.LGBMRegressor(objective="quantile", alpha=alpha, verbose=-1, **params)

    def fit(self, history: pd.DataFrame, target_day: date) -> None:
        """Train one model per quantile on all rows known at the cutoff of ``target_day``."""
        rows = self.training_rows(history, target_day)
        if rows.empty:
            raise ValueError(f"no training rows before {target_day}")
        last_day = rows["delivery_date"].max()
        is_val = rows["delivery_date"] > last_day - timedelta(days=self.validation_days)
        X, y = rows[self.feature_columns], rows["y"]
        for q in self.quantiles:
            model = self._regressor(q)
            model.fit(
                X.loc[~is_val], y.loc[~is_val],
                eval_X=(X.loc[is_val],),
                eval_y=(y.loc[is_val],),
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            )  # fmt: skip
            best = int(model.best_iteration_ or model.n_estimators)
            self.offsets[q] = self._calibration_offset(q, model, X.loc[is_val], y.loc[is_val])
            if self.refit_full_window:
                model = self._regressor(q, n_estimators=best).fit(X, y)
            self.models[q] = model
            self.best_iterations[q] = best
        self.last_fit_info = {
            "train_slots": len(rows),
            "train_first_day": rows["delivery_date"].min(),
            "train_last_day": last_day,
            **{f"best_iteration_{QUANTILE_COLUMNS[q]}": b for q, b in self.best_iterations.items()},
            **{f"offset_{QUANTILE_COLUMNS[q]}": o for q, o in self.offsets.items()},
        }

    def _calibration_offset(
        self, q: float, model: lgb.LGBMRegressor, X_val: pd.DataFrame, y_val: pd.Series
    ) -> float:
        """Shift that makes a share ``q`` of the held-out actuals fall below p_q (0 for p50)."""
        if not self.conformal_calibration or q == 0.5 or len(y_val) == 0:
            return 0.0
        residuals = y_val.to_numpy(dtype=float) - np.asarray(model.predict(X_val))
        return float(np.quantile(residuals, q))

    # ---------------------------------------------------------------- prediction
    def predict(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """``ts_utc, p10, p50, p90`` for every slot of ``target_day`` (missing quantiles NaN)."""
        if not self.models:
            raise RuntimeError("fit() first")
        rows = self._table.loc[self._table["delivery_date"] == target_day]
        X = rows[self.feature_columns]
        qs = sorted(self.models)
        raw = [np.asarray(self.models[q].predict(X)) + self.offsets.get(q, 0.0) for q in qs]
        preds = np.column_stack(raw)
        preds = np.sort(preds, axis=1)  # non-crossing quantiles
        out = pd.DataFrame({"ts_utc": rows.index})
        for col in QUANTILE_COLUMNS.values():
            out[col] = np.nan
        for i, q in enumerate(qs):
            out[QUANTILE_COLUMNS[q]] = preds[:, i]
        return out

    def feature_importance(self, quantile: float = 0.5) -> pd.Series:
        """Gain importance of the fitted model for ``quantile``."""
        booster = self.models[quantile].booster_
        gain = booster.feature_importance(importance_type="gain")
        return pd.Series(gain, index=self.feature_columns).sort_values(ascending=False)
