"""
Tests for MetricsCalculator
"""

import pytest
from evaluators.metrics_calculator import MetricsCalculator


def test_calculate_ttft():
    """Test TTFT calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    assert calculator.calculate_ttft() == 0.0


def test_calculate_ttl():
    """Test TTL calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    assert calculator.calculate_ttl() == 0.288


def test_calculate_itl():
    """Test ITL calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    itl = calculator.calculate_itl()
    assert len(itl) == 4
    assert itl[0] == pytest.approx(0.234)
    assert itl[1] == pytest.approx(0.018)
    assert itl[2] == pytest.approx(0.018)
    assert itl[3] == pytest.approx(0.018)


def test_calculate_tpot():
    """Test TPOT calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    # TPOT = (0.288 - 0.0) / 4 = 0.072
    assert calculator.calculate_tpot() == pytest.approx(0.072)


def test_calculate_token_rate():
    """Test token generation rate calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    # Token rate = 4 / ((0.288 - 0.0) / 1000) = 13888.89
    assert calculator.calculate_token_rate() == pytest.approx(13888.89, rel=0.01)


def test_calculate_all_metrics():
    """Test calculating all metrics at once"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    metrics = calculator.calculate_all()

    assert metrics['ttft'] == 0.0
    assert metrics['ttl'] == 0.288
    assert metrics['tpot'] == pytest.approx(0.072)
    assert metrics['token_rate'] == pytest.approx(13888.89, rel=0.01)
    assert len(metrics['itl']) == 4


def test_invalid_timestamps():
    """Test with invalid timestamps"""
    with pytest.raises(ValueError):
        MetricsCalculator([])

    with pytest.raises(ValueError):
        MetricsCalculator([0.1])  # Only one timestamp
