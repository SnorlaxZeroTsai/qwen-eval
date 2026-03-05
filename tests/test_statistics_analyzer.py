"""
Tests for StatisticsAnalyzer
"""

import pytest
import numpy as np
from evaluators.statistics_analyzer import StatisticsAnalyzer


def test_calculate_statistics():
    """Test statistics calculation"""
    analyzer = StatisticsAnalyzer()
    values = [100.0, 200.0, 300.0, 400.0, 500.0]

    stats = analyzer.calculate_statistics(values)

    assert stats['mean'] == 300.0
    assert stats['median'] == 300.0
    assert stats['min'] == 100.0
    assert stats['max'] == 500.0
    assert stats['count'] == 5
    assert stats['p50'] == 300.0
    assert 'p95' in stats
    assert 'p99' in stats
    assert 'std' in stats


def test_calculate_statistics_empty():
    """Test with empty list"""
    analyzer = StatisticsAnalyzer()
    with pytest.raises(ValueError):
        analyzer.calculate_statistics([])


def test_group_by_scenario():
    """Test grouping by scenario"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'scenario_id': 'S_S', 'ttft': 100.0, 'tpot': 10.0, 'ttl': 200.0},
        {'scenario_id': 'S_S', 'ttft': 150.0, 'tpot': 12.0, 'ttl': 250.0},
        {'scenario_id': 'M_M', 'ttft': 200.0, 'tpot': 15.0, 'ttl': 300.0},
    ]

    result = analyzer.group_by_scenario(data, ['ttft', 'tpot', 'ttl'])

    assert 'S_S' in result
    assert 'M_M' in result
    assert result['S_S']['ttft']['mean'] == 125.0
    assert result['S_S']['ttft']['count'] == 2
    assert result['M_M']['ttft']['mean'] == 200.0


def test_group_by_batch_size():
    """Test grouping by batch size"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'batch_size': 1, 'ttft': 100.0, 'throughput': 10.0},
        {'batch_size': 1, 'ttft': 150.0, 'throughput': 12.0},
        {'batch_size': 8, 'ttft': 200.0, 'throughput': 50.0},
    ]

    result = analyzer.group_by_batch_size(data, ['ttft', 'throughput'])

    assert 1 in result
    assert 8 in result
    assert result[1]['ttft']['mean'] == 125.0
    assert result[8]['throughput']['mean'] == 50.0


def test_group_by_concurrency():
    """Test grouping by concurrency level"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'concurrency': 1, 'ttft': 100.0, 'ttl': 200.0},
        {'concurrency': 1, 'ttft': 150.0, 'ttl': 250.0},
        {'concurrency': 10, 'ttft': 300.0, 'ttl': 600.0},
    ]

    result = analyzer.group_by_concurrency(data, ['ttft', 'ttl'])

    assert 1 in result
    assert 10 in result
    assert result[1]['ttft']['mean'] == 125.0
    assert result[10]['ttft']['mean'] == 300.0
