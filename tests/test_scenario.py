"""
Tests for Scenario classification
"""

import pytest
from evaluators.scenario import Scenario, ScenarioClassifier


def test_scenario_from_tokens():
    """Test creating scenario from token counts"""
    # Short input, short output
    s_s = Scenario.from_tokens(50, 50)
    assert s_s.input_length == "short"
    assert s_s.output_length == "short"
    assert s_s.id == "S_S"

    # Medium input, medium output
    m_m = Scenario.from_tokens(500, 200)
    assert m_m.input_length == "medium"
    assert m_m.output_length == "medium"
    assert m_m.id == "M_M"

    # Long input, long output
    l_l = Scenario.from_tokens(1500, 600)
    assert l_l.input_length == "long"
    assert l_l.output_length == "long"
    assert l_l.id == "L_L"


def test_scenario_boundaries():
    """Test scenario boundary conditions"""
    # Boundary: short/medium (input)
    s_m = Scenario.from_tokens(100, 100)  # 100 is still short
    assert s_m.input_length == "short"

    # Boundary: medium/long (input)
    m_l = Scenario.from_tokens(1000, 100)  # 1000 is long
    assert m_l.input_length == "long"

    # Boundary: short/medium (output)
    s_m2 = Scenario.from_tokens(50, 100)  # 100 is medium
    assert s_m2.output_length == "medium"

    # Boundary: medium/long (output)
    m_l2 = Scenario.from_tokens(500, 500)  # 500 is long
    assert m_l2.output_length == "long"


def test_all_9_scenarios():
    """Test all 9 scenario combinations"""
    scenarios = [
        (50, 50, "S_S"),
        (50, 200, "S_M"),
        (50, 600, "S_L"),
        (500, 50, "M_S"),
        (500, 200, "M_M"),
        (500, 600, "M_L"),
        (1500, 50, "L_S"),
        (1500, 200, "L_M"),
        (1500, 600, "L_L"),
    ]

    for input_tokens, output_tokens, expected_id in scenarios:
        scenario = Scenario.from_tokens(input_tokens, output_tokens)
        assert scenario.id == expected_id


def test_scenario_classifier():
    """Test ScenarioClassifier"""
    classifier = ScenarioClassifier()

    result = classifier.classify(50, 50, batch_size=1, concurrency=5)

    assert result['scenario_id'] == "S_S"
    assert result['input_length'] == "short"
    assert result['output_length'] == "short"
    assert result['batch_size'] == 1
    assert result['concurrency'] == 5


def test_scenario_classifier_edge_cases():
    """Test ScenarioClassifier with edge cases"""
    classifier = ScenarioClassifier()

    # Very small tokens
    result = classifier.classify(1, 1)
    assert result['scenario_id'] == "S_S"

    # Very large tokens
    result = classifier.classify(10000, 5000)
    assert result['scenario_id'] == "L_L"
