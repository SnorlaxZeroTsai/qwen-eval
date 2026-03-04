import pytest
from unittest.mock import Mock, patch, MagicMock
from evaluators.bedrock import BedrockEvaluator

@pytest.fixture
def bedrock_config():
    return {
        'model': {'name': 'qwen-qwen2.5-coder-32b-instruct'},
        'deployment': {
            'bedrock': {
                'region': 'us-east-1',
                'model_id': 'qwen-qwen2.5-coder-32b-instruct',
            }
        }
    }

def test_bedrock_evaluator_init(bedrock_config):
    with patch('evaluators.bedrock.boto3.client'):
        evaluator = BedrockEvaluator(bedrock_config)
        assert evaluator.region == 'us-east-1'
        assert evaluator.model_id == 'qwen-qwen2.5-coder-32b-instruct'

@patch('evaluators.bedrock.boto3.client')
def test_load_model(mock_boto3_client, bedrock_config):
    mock_client = MagicMock()
    mock_boto3_client.return_value = mock_client

    # Mock 成功回應
    mock_client.invoke_model.return_value = {
        'body': MagicMock()
    }

    evaluator = BedrockEvaluator(bedrock_config)
    evaluator.load_model()
    assert evaluator.is_initialized()
