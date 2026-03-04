"""
並發測試框架
"""

import asyncio
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from .base import BaseEvaluator

@dataclass
class ConcurrentTestResult:
    """並發測試結果"""
    concurrent_level: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    latencies: List[float]
    error_rate: float
    mean_latency: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    throughput: float

class ConcurrentTester:
    """並發測試執行器"""

    def __init__(self, evaluator: BaseEvaluator, test_cases: List[Dict]):
        self.evaluator = evaluator
        self.test_cases = test_cases

    async def run_concurrent_test(
        self,
        concurrent_level: int,
        test_duration: int = 300,
    ) -> ConcurrentTestResult:
        """
        執行並發測試

        Args:
            concurrent_level: 並發數
            test_duration: 測試持續時間（秒）
        """
        results = []
        errors = []
        start_time = time.time()

        # 建立並發任務
        tasks = []
        for i in range(concurrent_level):
            task = self._worker(
                worker_id=i,
                end_time=start_time + test_duration,
                results=results,
                errors=errors
            )
            tasks.append(task)

        # 執行所有並發任務
        await asyncio.gather(*tasks, return_exceptions=True)

        # 計算統計
        actual_duration = time.time() - start_time
        latencies = [r['latency'] for r in results]

        return ConcurrentTestResult(
            concurrent_level=concurrent_level,
            total_requests=len(results) + len(errors),
            successful_requests=len(results),
            failed_requests=len(errors),
            latencies=latencies,
            error_rate=len(errors) / (len(results) + len(errors)) if results + errors else 0,
            mean_latency=np.mean(latencies) if latencies else 0,
            p50_latency=np.percentile(latencies, 50) if latencies else 0,
            p95_latency=np.percentile(latencies, 95) if latencies else 0,
            p99_latency=np.percentile(latencies, 99) if latencies else 0,
            throughput=len(results) / actual_duration
        )

    async def _worker(
        self,
        worker_id: int,
        end_time: float,
        results: List,
        errors: List
    ):
        """工作執行緒：持續發送請求直到測試結束"""
        case_index = 0

        while time.time() < end_time:
            try:
                # 循環使用測試案例
                test_case = self.test_cases[case_index % len(self.test_cases)]
                case_index += 1

                # 執行推論
                start = time.time()
                result = self.evaluator.generate(
                    prompt=test_case.get('task', ''),
                    max_tokens=test_case.get('max_tokens', 512)
                )
                latency = time.time() - start

                results.append({
                    'worker_id': worker_id,
                    'test_case_id': test_case.get('id'),
                    'latency': latency,
                })

            except Exception as e:
                errors.append({
                    'worker_id': worker_id,
                    'error': str(e),
                    'timestamp': time.time()
                })
                # 發生錯誤時稍等一下再重試
                await asyncio.sleep(1)
