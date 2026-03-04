import pytest
import asyncio
from unittest.mock import Mock
from evaluators.concurrent_tester import ConcurrentTester, ConcurrentTestResult
from evaluators.base import BaseEvaluator, GenerationResult

class MockEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__({})
        self._initialized = True

    def load_model(self):
        pass

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
        import time
        time.sleep(0.1)  # 模擬推論時間
        return GenerationResult(
            output="mock output",
            latency=0.1,
            input_tokens=10,
            output_tokens=20,
        )

    def get_metrics(self):
        return {}

    def cleanup(self):
        pass

@pytest.mark.asyncio
async def test_concurrent_tester():
    evaluator = MockEvaluator()
    test_cases = [
        {'id': '1', 'task': 'test 1', 'max_tokens': 100},
        {'id': '2', 'task': 'test 2', 'max_tokens': 100},
    ]

    tester = ConcurrentTester(evaluator, test_cases)
    result = await tester.run_concurrent_test(
        concurrent_level=2,
        test_duration=2  # 2 秒
    )

    assert result.concurrent_level == 2
    assert result.successful_requests > 0
    assert result.mean_latency > 0
