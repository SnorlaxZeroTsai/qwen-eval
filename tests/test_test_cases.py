import pytest
from evaluators.test_cases import TestCaseLoader
from pathlib import Path
import yaml

@pytest.fixture
def sample_test_cases(tmp_path):
    """建立範例測試案例"""
    hdl_path = tmp_path / "hdl" / "short"
    hdl_path.mkdir(parents=True)

    case1 = {
        'id': 'test_001',
        'category': 'hdl',
        'subcategory': 'short',
        'task': 'test task 1',
        'difficulty': 'beginner',
    }

    with open(hdl_path / 'test_001.yaml', 'w') as f:
        yaml.dump(case1, f)

    return tmp_path

def test_loader_init(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    assert loader.base_path == sample_test_cases

def test_load_test_cases(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_test_cases(categories=['hdl'], subcategories=['short'])

    assert len(cases) == 1
    assert cases[0]['id'] == 'test_001'

def test_load_by_length(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_by_length('short')

    assert len(cases) == 1

def test_get_statistics(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_test_cases()
    stats = loader.get_statistics(cases)

    assert stats['total'] == 1
    assert stats['by_category']['hdl'] == 1
