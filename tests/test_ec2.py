import pytest
from unittest.mock import Mock, patch, MagicMock
from evaluators.ec2 import EC2Evaluator

@pytest.fixture
def ec2_config():
    return {
        'model': {'name': 'qwen-qwen2.5-coder-32b-instruct'},
        'deployment': {
            'ec2': {
                'region': 'us-east-1',
                'instance_type': 'p4d.24xlarge',
                'ami_id': 'ami-xxxxxxxx',
            }
        }
    }

def test_ec2_evaluator_init(ec2_config):
    with patch('evaluators.ec2.boto3.client'):
        evaluator = EC2Evaluator(ec2_config)
        assert evaluator.region == 'us-east-1'
        assert evaluator.instance_type == 'p4d.24xlarge'

def test_get_instance_pricing(ec2_config):
    with patch('evaluators.ec2.boto3.client'):
        evaluator = EC2Evaluator(ec2_config)
        assert evaluator._get_instance_pricing() == 32.77
