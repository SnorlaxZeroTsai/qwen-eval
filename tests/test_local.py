import pytest
from unittest.mock import Mock, patch
from evaluators.local import LocalEvaluator

@pytest.fixture
def local_config():
    return {
        'model': {'name': 'test-model'},
        'deployment': {
            'local': {
                'host': '127.0.0.1',
                'port': 8000,
            }
        }
    }

def test_local_evaluator_init(local_config):
    evaluator = LocalEvaluator(local_config)
    assert evaluator.base_url == "http://127.0.0.1:8000/v1"
    assert not evaluator.is_initialized()

@patch('evaluators.local.LocalEvaluator._is_server_running')
def test_load_model_with_running_server(mock_is_running, local_config):
    mock_is_running.return_value = True

    with patch('evaluators.local.OpenAI'):
        evaluator = LocalEvaluator(local_config)
        evaluator.load_model()
        assert evaluator.is_initialized()
