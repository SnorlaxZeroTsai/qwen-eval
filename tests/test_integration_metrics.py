"""
Integration tests for metrics enhancement workflow
"""

import pytest
from evaluators import (
    MetricsCalculator,
    StatisticsAnalyzer,
    Scenario,
    ScenarioClassifier,
    ReportGenerator
)


def test_complete_metrics_workflow():
    """Test complete workflow from timestamps to statistics"""
    # Step 1: Simulate token timestamps
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288, 0.306]

    # Step 2: Calculate metrics
    calculator = MetricsCalculator(timestamps)
    metrics = calculator.calculate_all()

    assert metrics['ttft'] == 0.0
    assert metrics['ttl'] == 0.306
    assert metrics['num_tokens'] == 5

    # Step 3: Classify scenario
    input_tokens = 50
    output_tokens = metrics['num_tokens']
    scenario = Scenario.from_tokens(input_tokens, output_tokens)

    assert scenario.id == "S_S"

    # Step 4: Collect multiple results and analyze
    results = []
    for i in range(10):
        timestamps = [0.0, 0.2 + i*0.01, 0.4 + i*0.01]
        calc = MetricsCalculator(timestamps)
        metrics = calc.calculate_all()

        results.append({
            'scenario_id': scenario.id,
            'ttft': metrics['ttft'],
            'tpot': metrics['tpot'],
            'ttl': metrics['ttl'],
            'batch_size': 1,
            'concurrency': 1
        })

    # Step 5: Analyze statistics
    analyzer = StatisticsAnalyzer()
    stats_by_scenario = analyzer.group_by_scenario(
        results,
        ['ttft', 'tpot', 'ttl']
    )

    assert 'S_S' in stats_by_scenario
    assert stats_by_scenario['S_S']['ttft']['count'] == 10
    assert 'mean' in stats_by_scenario['S_S']['ttft']

    # Step 6: Generate report
    metadata = {
        'environment': 'Test Environment',
        'test_date': '2026-03-05',
        'model': 'Test Model'
    }

    generator = ReportGenerator(stats_by_scenario, metadata)
    layer1_report = generator.generate_layer1_report()
    layer2_report = generator.generate_layer2_report()

    assert '# Layer 1: Executive Summary' in layer1_report
    assert '# Layer 2: Scenario Analysis' in layer2_report
    assert 'Test Environment' in layer1_report


def test_multi_scenario_analysis():
    """Test analysis across multiple scenarios"""
    analyzer = StatisticsAnalyzer()

    # Generate data for different scenarios
    results = []
    scenarios_data = [
        (50, 50, 'S_S'),
        (500, 200, 'M_M'),
        (1500, 600, 'L_L'),
    ]

    for input_tokens, output_tokens, expected_id in scenarios_data:
        scenario = Scenario.from_tokens(input_tokens, output_tokens)

        for i in range(5):
            results.append({
                'scenario_id': scenario.id,
                'ttft': 100.0 + i * 10,
                'tpot': 10.0 + i,
                'ttl': 200.0 + i * 20,
                'batch_size': 1,
                'concurrency': 1
            })

    # Analyze by scenario
    stats = analyzer.group_by_scenario(results, ['ttft', 'tpot', 'ttl'])

    assert 'S_S' in stats
    assert 'M_M' in stats
    assert 'L_L' in stats
    assert stats['S_S']['ttft']['count'] == 5


def test_batch_size_analysis():
    """Test batch size analysis"""
    analyzer = StatisticsAnalyzer()

    results = []
    for batch_size in [1, 8, 16]:
        for i in range(10):
            results.append({
                'scenario_id': 'S_S',
                'ttft': 100.0 + batch_size,
                'throughput': 10.0 * batch_size,
                'batch_size': batch_size,
                'concurrency': 1
            })

    stats = analyzer.group_by_batch_size(results, ['ttft', 'throughput'])

    assert 1 in stats
    assert 8 in stats
    assert 16 in stats
    assert stats[1]['throughput']['mean'] == pytest.approx(10.0)
    assert stats[8]['throughput']['mean'] == pytest.approx(80.0)


def test_concurrency_analysis():
    """Test concurrency analysis"""
    analyzer = StatisticsAnalyzer()

    results = []
    for concurrency in [1, 10, 50]:
        for i in range(10):
            results.append({
                'scenario_id': 'S_S',
                'ttft': 100.0 * (1 + concurrency / 10),
                'ttl': 200.0 * (1 + concurrency / 10),
                'concurrency': concurrency
            })

    stats = analyzer.group_by_concurrency(results, ['ttft', 'ttl'])

    assert 1 in stats
    assert 10 in stats
    assert 50 in stats
