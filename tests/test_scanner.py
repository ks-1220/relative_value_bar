"""
Unit tests for analytics.scanner module.

Verifies trading signal logic ('BUY', 'SELL', 'HOLD') for scalar
Z-scores against default and custom threshold boundaries.
"""

import numpy as np
import pytest

from analytics.scanner import generate_signal


def test_signal_buy():
    """Verify Z-score below -2.0 triggers 'BUY' signal."""
    assert generate_signal(-2.5) == "BUY"
    assert generate_signal(-3.1) == "BUY"


def test_signal_sell():
    """Verify Z-score above +2.0 triggers 'SELL' signal."""
    assert generate_signal(2.5) == "SELL"
    assert generate_signal(4.2) == "SELL"


def test_signal_hold():
    """Verify Z-scores between -2.0 and +2.0 trigger 'HOLD' signal."""
    assert generate_signal(0.0) == "HOLD"
    assert generate_signal(1.5) == "HOLD"
    assert generate_signal(-1.5) == "HOLD"


def test_signal_boundary_positive():
    """Verify boundary Z-score = +2.0 exactly yields 'HOLD' signal."""
    assert generate_signal(2.0) == "HOLD"


def test_signal_boundary_negative():
    """Verify boundary Z-score = -2.0 exactly yields 'HOLD' signal."""
    assert generate_signal(-2.0) == "HOLD"


def test_signal_custom_threshold():
    """Verify signal generation with custom threshold (e.g. threshold=1.5)."""
    assert generate_signal(1.7, threshold=1.5) == "SELL"
    assert generate_signal(-1.7, threshold=1.5) == "BUY"
    assert generate_signal(1.2, threshold=1.5) == "HOLD"
    assert generate_signal(-1.2, threshold=1.5) == "HOLD"
    assert generate_signal(1.5, threshold=1.5) == "HOLD"
    assert generate_signal(-1.5, threshold=1.5) == "HOLD"


def test_signal_nan():
    """Verify NaN Z-score returns 'HOLD'."""
    assert generate_signal(np.nan) == "HOLD"
