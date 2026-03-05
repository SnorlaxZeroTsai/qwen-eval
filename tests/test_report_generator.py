"""
Tests for ReportGenerator
"""

import pytest
from evaluators.report_generator import ReportGenerator


def test_report_generator_initialization():
    """Test ReportGenerator initialization"""
    metadata = {
        'environment': 'NVIDIA GB10',
        'hardware': 'RTX 5090 (24GB)',
        'test_date': '2026-03-05',
        'model': 'Qwen3-Code-30B'
    }

    generator = ReportGenerator({}, metadata)

    assert generator.metadata == metadata
    assert generator.data == {}


def test_report_generator_generate_layer1_structure():
    """Test Layer 1 report generation creates structure"""
    metadata = {'environment': 'test'}
    generator = ReportGenerator({}, metadata)

    report = generator.generate_layer1_report()

    assert isinstance(report, str)
    assert '# Layer 1: Executive Summary' in report
    assert '## Environment' in report


def test_report_generator_generate_layer2_structure():
    """Test Layer 2 report generation creates structure"""
    metadata = {'environment': 'test'}
    generator = ReportGenerator({}, metadata)

    report = generator.generate_layer2_report()

    assert isinstance(report, str)
    assert '# Layer 2: Scenario Analysis' in report
