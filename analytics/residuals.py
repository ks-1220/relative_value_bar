"""
Module for computing regression residuals and Ornstein-Uhlenbeck half-life.
"""
import logging
import pandas as pd
import numpy as np
from statsmodels.tsa.ar_model import AutoReg
from .regression import rolling_ols

logger = logging.getLogger(__name__)

def compute_residuals(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """
    Compute residuals (actual - predicted).
    
    Args:
        actual (pd.Series): Actual values.
        predicted (pd.Series): Predicted values.
        
    Returns:
        pd.Series: Residuals.
    """
    return actual - predicted

def compute_rolling_residuals(log_price_y: pd.Series, log_price_x: pd.Series, window: int = 60) -> pd.DataFrame:
    """
    Compute rolling residuals using rolling OLS on log prices.
    
    Args:
        log_price_y (pd.Series): Log price of the dependent variable.
        log_price_x (pd.Series): Log price of the independent variable.
        window (int): Rolling window size.
        
    Returns:
        pd.DataFrame: DataFrame containing [alpha, beta, predicted, residual].
    """
    return rolling_ols(log_price_y, log_price_x, window=window)

def compute_ou_half_life(residuals: pd.Series) -> float:
    """
    Compute Ornstein-Uhlenbeck half-life via AR(1) on the residual series.
    half_life = -ln(2) / ln(phi) where phi is the AR(1) coefficient.
    
    Args:
        residuals (pd.Series): Residual series to analyze.
        
    Returns:
        float: The half-life. Returns np.inf if not mean-reverting or on error.
    """
    res_clean = residuals.dropna()
    if len(res_clean) < 3:
        return np.inf
        
    try:
        model = AutoReg(res_clean.values, lags=1, trend='c')
        ar_res = model.fit()
        phi = ar_res.params[1]
        
        if phi >= 1 or phi <= 0:
            return np.inf
            
        half_life = -np.log(2) / np.log(phi)
        return half_life
        
    except Exception as e:
        logger.error(f"Error computing OU half-life: {e}")
        return np.inf
