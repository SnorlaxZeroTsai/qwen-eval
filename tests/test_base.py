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

if __name__ == '__main__':
    pytest tests/test_base.py -v
