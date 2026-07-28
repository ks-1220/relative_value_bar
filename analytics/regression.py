"""
Ordinary Least Squares (OLS) and rolling OLS regression analytics.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class RegressionResult:
    """Dataclass holding OLS regression outputs."""

    alpha: float
    beta: float
    r_squared: float
    residuals: pd.Series
    predicted: pd.Series
    std_err: float = 0.0
    p_value_alpha: float = 0.0
    p_value_beta: float = 0.0

    @property
    def fitted_values(self) -> pd.Series:
        """Alias for predicted values to support fitted_values interface."""
        return self.predicted


def fit_ols(x: pd.Series, y: pd.Series) -> RegressionResult:
    """Fit Ordinary Least Squares linear regression y ~ alpha + beta * x.

    Args:
        x: Independent variable (e.g. log price of stock A).
        y: Dependent variable (e.g. log price of stock B).

    Returns:
        RegressionResult object with alpha, beta, R^2, predicted, and residuals.
    """
    valid = ~(x.isna() | y.isna())
    x_clean = x[valid]
    y_clean = y[valid]

    if len(x_clean) < 2:
        empty_ser = pd.Series(np.nan, index=x.index)
        return RegressionResult(
            alpha=np.nan,
            beta=np.nan,
            r_squared=np.nan,
            residuals=empty_ser,
            predicted=empty_ser,
        )

    x_vals = x_clean.values
    y_vals = y_clean.values

    cov = np.cov(x_vals, y_vals, bias=False)
    var_x = cov[0, 0]
    cov_xy = cov[0, 1]

    if var_x == 0:
        beta = 0.0
        alpha = float(np.mean(y_vals))
    else:
        beta = float(cov_xy / var_x)
        alpha = float(np.mean(y_vals) - beta * np.mean(x_vals))

    predicted_clean = alpha + beta * x_vals
    residuals_clean = y_vals - predicted_clean

    ss_tot = np.sum((y_vals - np.mean(y_vals)) ** 2)
    ss_res = np.sum(residuals_clean**2)

    if ss_tot == 0:
        r_squared = 1.0 if ss_res == 0 else 0.0
    else:
        r_squared = float(max(0.0, 1.0 - (ss_res / ss_tot)))

    predicted = pd.Series(np.nan, index=x.index)
    residuals = pd.Series(np.nan, index=x.index)

    predicted.loc[valid] = predicted_clean
    residuals.loc[valid] = residuals_clean

    return RegressionResult(
        alpha=alpha,
        beta=beta,
        r_squared=r_squared,
        residuals=residuals,
        predicted=predicted,
    )


def rolling_ols(
    x: pd.Series, y: pd.Series, window: int = 60, out_of_sample: bool = True
) -> pd.DataFrame:
    """Perform rolling OLS regression y ~ alpha + beta * x over a rolling window.

    Args:
        x: Independent variable series (log price of stock X).
        y: Dependent variable series (log price of stock Y).
        window: Rolling window size in periods (default 60).
        out_of_sample: If True, trains alpha/beta on window [t-W, t-1] and applies
            out-of-sample prediction to bar t, eliminating look-ahead bias.

    Returns:
        DataFrame with columns ['alpha', 'beta', 'predicted', 'residual'],
        matching index of input series. First `window` rows are NaN if out_of_sample
        is True, or first (window - 1) if False.
    """
    n = len(x)
    alpha_arr = np.full(n, np.nan)
    beta_arr = np.full(n, np.nan)
    pred_arr = np.full(n, np.nan)
    res_arr = np.full(n, np.nan)

    x_vals = x.values
    y_vals = y.values

    start_idx = window if out_of_sample else window - 1

    for i in range(start_idx, n):
        # Determine training window boundaries
        if out_of_sample:
            # Train on bars [i - window : i] (excludes current bar i)
            x_win = x_vals[i - window : i]
            y_win = y_vals[i - window : i]
        else:
            # Train on bars [i - window + 1 : i + 1] (includes current bar i)
            x_win = x_vals[i - window + 1 : i + 1]
            y_win = y_vals[i - window + 1 : i + 1]

        valid_win = ~(np.isnan(x_win) | np.isnan(y_win))
        if np.sum(valid_win) < 2:
            continue

        xw = x_win[valid_win]
        yw = y_win[valid_win]

        cov = np.cov(xw, yw, bias=False)
        var_x = cov[0, 0]
        cov_xy = cov[0, 1]

        if var_x == 0:
            b = 0.0
            a = float(np.mean(yw))
        else:
            b = float(cov_xy / var_x)
            a = float(np.mean(yw) - b * np.mean(xw))

        curr_x = x_vals[i]
        curr_y = y_vals[i]

        pred = a + b * curr_x
        res = curr_y - pred

        alpha_arr[i] = a
        beta_arr[i] = b
        pred_arr[i] = pred
        res_arr[i] = res

    result_df = pd.DataFrame(
        {
            "alpha": alpha_arr,
            "beta": beta_arr,
            "predicted": pred_arr,
            "residual": res_arr,
        },
        index=x.index,
    )

    return result_df
