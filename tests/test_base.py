import pytest
from evaluators.base import BaseEvaluator, GenerationResult
from evaluators.metrics import PerformanceMetrics

def test_generation_result():
    result = GenerationResult(
        output="test",
        latency=1.0,
        input_tokens=10,
        output_tokens=20
    )
    assert result.output == "test"
    assert result.latency == 1.0
    assert result.error is None

def test_performance_metrics():
    metrics = PerformanceMetrics()
    metrics.add_measurement(1.0, 10, 20)
    metrics.add_measurement(2.0, 15, 25)

    stats = metrics.get_statistics()
    assert stats['latency']['mean'] == 1.5
    assert stats['tokens']['total_input'] == 25


def test_generation_result_with_timestamps():
    """Test GenerationResult with timestamps for per-token metrics"""
    result = GenerationResult(
        output="test output",
        latency=1.5,
        input_tokens=100,
        output_tokens=50,
        timestamps=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    )

    assert result.output == "test output"
    assert result.latency == 1.5
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert result.timestamps == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert result.error is None


def test_generation_result_with_error():
    """Test GenerationResult with error"""
    result = GenerationResult(
        output="",
        latency=0.5,
        input_tokens=0,
        output_tokens=0,
        error="Connection timeout"
    )

    assert result.error == "Connection timeout"
    assert result.output == ""


def test_generation_result_backwards_compatible():
    """Test that old code without timestamps still works"""
    result = GenerationResult(
        output="test",
        latency=1.0,
        input_tokens=50,
        output_tokens=25
        # timestamps is optional
    )

    assert result.output == "test"
    assert result.timestamps is None
