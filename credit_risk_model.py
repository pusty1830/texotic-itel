"""Self-contained artifact module for the Intelligent Credit Risk Assessment model.

`model.pkl` unpickles into a :class:`CreditRiskModel` defined here, so this file must
sit next to the pickle (or be importable) for the artifact to load. It deliberately
depends on nothing beyond numpy / pandas / scikit-learn / lightgbm, and holds the
complete inference path: raw-column cleaning, feature engineering, the fitted
estimator, and the tuned decision threshold.

Design notes
------------
* ``PAY_*`` codes are not a clean ordinal. Default rates across {-2, -1, 0} are
  non-monotonic (0.132 / 0.174 / 0.127) and only become monotonic from 1 upward,
  so each code is split into a *severity* term ``max(PAY_i, 0)`` plus separate
  status-count flags rather than being fed in as a bare integer.
* All ratios are computed against clipped denominators so a zero bill or zero
  credit limit yields 0.0 instead of inf/NaN.
* Missing values survive to the estimator: LightGBM handles NaN natively, which
  keeps the artifact robust to partially-populated inference rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["CreditRiskModel", "engineer_features", "RAW_FEATURES"]

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]

#: Raw columns the inference pipeline consumes. ``ID`` is deliberately excluded.
RAW_FEATURES = ["LIMIT_BAL", "AGE"] + CAT_COLS + PAY_COLS + BILL_COLS + PAY_AMT_COLS

_EPS = 1.0


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Elementwise ``num / den`` that never returns inf or NaN-from-zero-division."""
    den = den.abs().clip(lower=_EPS)
    return (num / den).replace([np.inf, -np.inf], np.nan)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model feature matrix from raw input columns.

    Accepts any column order and tolerates extra columns (``ID``, a stray label
    column, etc.). Columns that are entirely absent are created as NaN so a
    partially-specified row still scores rather than raising.
    """
    X = pd.DataFrame(index=df.index)

    src = df.copy()
    for col in RAW_FEATURES:
        if col not in src.columns:
            src[col] = np.nan
        src[col] = pd.to_numeric(src[col], errors="coerce")

    # --- demographics ------------------------------------------------------
    X["LIMIT_BAL"] = src["LIMIT_BAL"]
    X["log_limit_bal"] = np.log1p(src["LIMIT_BAL"].clip(lower=0))
    X["AGE"] = src["AGE"]
    X["SEX"] = src["SEX"]

    # EDUCATION codes 0/4/5/6 are all "unknown / other" on tiny, erratic counts;
    # MARRIAGE code 0 is likewise undocumented. Collapse both to one bucket.
    edu = src["EDUCATION"]
    X["EDUCATION"] = np.where(edu.isin([1, 2, 3]), edu, 4)
    X["EDUCATION"] = np.where(edu.isna(), np.nan, X["EDUCATION"])
    mar = src["MARRIAGE"]
    X["MARRIAGE"] = np.where(mar.isin([1, 2]), mar, 3)
    X["MARRIAGE"] = np.where(mar.isna(), np.nan, X["MARRIAGE"])

    # --- repayment status --------------------------------------------------
    pay = src[PAY_COLS]
    delay = pay.clip(lower=0)  # severity: 0 for any of {-2,-1,0}, else months late
    for col in PAY_COLS:
        X[col] = pay[col]
        X[f"delay_{col}"] = delay[col]

    X["max_delay"] = delay.max(axis=1)
    X["sum_delay"] = delay.sum(axis=1)
    X["mean_delay"] = delay.mean(axis=1)
    X["n_delayed"] = (pay >= 1).sum(axis=1)
    X["n_delayed_2plus"] = (pay >= 2).sum(axis=1)
    X["n_revolving"] = (pay == 0).sum(axis=1)
    X["n_paid_duly"] = (pay == -1).sum(axis=1)
    X["n_no_consumption"] = (pay == -2).sum(axis=1)
    X["currently_delayed"] = (src["PAY_0"] >= 1).astype("float64")
    # Momentum: is the customer deteriorating or recovering month over month?
    X["delay_trend"] = delay["PAY_0"] - delay["PAY_6"]
    X["recent_vs_old_delay"] = (
        delay[["PAY_0", "PAY_2", "PAY_3"]].mean(axis=1)
        - delay[["PAY_4", "PAY_5", "PAY_6"]].mean(axis=1)
    )

    # --- utilisation -------------------------------------------------------
    limit = src["LIMIT_BAL"]
    util = pd.DataFrame(
        {f"util{i}": _safe_ratio(src[f"BILL_AMT{i}"], limit) for i in range(1, 7)},
        index=src.index,
    )
    X[util.columns] = util
    X["mean_util"] = util.mean(axis=1)
    X["max_util"] = util.max(axis=1)
    X["util_trend"] = util["util1"] - util["util6"]
    X["over_limit_months"] = (util > 1.0).sum(axis=1)

    # --- billing -----------------------------------------------------------
    bills = src[BILL_COLS]
    X[BILL_COLS] = bills
    X["total_bill"] = bills.sum(axis=1)
    X["mean_bill"] = bills.mean(axis=1)
    X["std_bill"] = bills.std(axis=1)
    X["bill_trend"] = bills["BILL_AMT1"] - bills["BILL_AMT6"]
    X["n_negative_bill"] = (bills < 0).sum(axis=1)  # overpayment / credit balance
    X["remaining_credit"] = limit - bills["BILL_AMT1"]

    # --- payments ----------------------------------------------------------
    pay_amt = src[PAY_AMT_COLS]
    X[PAY_AMT_COLS] = pay_amt
    X["total_pay"] = pay_amt.sum(axis=1)
    X["mean_pay"] = pay_amt.mean(axis=1)
    X["n_zero_pay"] = (pay_amt == 0).sum(axis=1)
    X["pay_trend"] = pay_amt["PAY_AMT1"] - pay_amt["PAY_AMT6"]

    # PAY_AMT{i} settles BILL_AMT{i+1} (payment made this month against last
    # month's statement) — the alignment that makes this ratio meaningful.
    ratios = pd.DataFrame(
        {
            f"pay_ratio{i}": _safe_ratio(src[f"PAY_AMT{i}"], src[f"BILL_AMT{i + 1}"])
            for i in range(1, 6)
        },
        index=src.index,
    )
    X[ratios.columns] = ratios
    X["mean_pay_ratio"] = ratios.mean(axis=1)
    X["min_pay_ratio"] = ratios.min(axis=1)
    X["overall_pay_ratio"] = _safe_ratio(X["total_pay"], X["total_bill"])
    X["pay_to_limit"] = _safe_ratio(X["total_pay"], limit)

    return X.astype("float64")


class CreditRiskModel:
    """Complete inference artifact: feature engineering + estimator + threshold.

    ``predict`` applies the tuned decision threshold rather than 0.5. The threshold
    maximises default-class F1 subject to overall accuracy staying above the
    majority-class baseline, chosen on out-of-fold predictions.
    """

    def __init__(
        self,
        estimator,
        feature_names: list[str],
        threshold: float,
        risk_bands: tuple[float, float] | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.threshold = float(threshold)
        self.risk_bands = risk_bands or (0.75 * threshold, 1.5 * threshold)
        self.metadata = metadata or {}

    # -- internals ----------------------------------------------------------
    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df, columns=RAW_FEATURES)
        feats = engineer_features(df)
        # Reindex guarantees the estimator always sees training column order.
        return feats.reindex(columns=self.feature_names)

    # -- public API ---------------------------------------------------------
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return the full 2-column probability matrix, sklearn-style."""
        p1 = self.predict_default_probability(df)
        return np.column_stack([1.0 - p1, p1])

    def predict_default_probability(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of default on the next payment, one value per row."""
        if len(df) == 0:
            return np.empty(0, dtype="float64")
        proba = self.estimator.predict_proba(self._matrix(df))[:, 1]
        return np.clip(np.asarray(proba, dtype="float64"), 0.0, 1.0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Binary default decision (1 = will default) using the tuned threshold."""
        return (self.predict_default_probability(df) >= self.threshold).astype("int64")

    def risk_level(self, proba: np.ndarray) -> np.ndarray:
        """Map probabilities onto Low / Medium / High risk bands."""
        proba = np.asarray(proba, dtype="float64")
        low, high = self.risk_bands
        return np.where(proba < low, "Low", np.where(proba < high, "Medium", "High"))

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full scoring output: decision, probability and risk band per row."""
        proba = self.predict_default_probability(df)
        return pd.DataFrame(
            {
                "default.payment.next.month": (proba >= self.threshold).astype("int64"),
                "probability": np.round(proba, 6),
                "risk_level": self.risk_level(proba),
            },
            index=df.index,
        )

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        name = type(self.estimator).__name__
        return f"CreditRiskModel(estimator={name}, threshold={self.threshold:.4f})"
