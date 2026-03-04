"""
模擬評估器 - 用於測試框架功能
"""

import time
import random
from typing import Dict, Any
from .base import BaseEvaluator, GenerationResult
from .metrics import PerformanceMetrics

class MockEvaluator(BaseEvaluator):
    """模擬評估器，用於測試框架功能"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.latency_base = 0.5  # 基礎延遲（秒）
        self.latency_variance = 0.3  # 延遲變化範圍
        self.metrics = PerformanceMetrics()

    def load_model(self) -> None:
        """模擬載入模型"""
        print(f"✓ 模擬評估器初始化完成 (模型: {self.model_name})")
        self._initialized = True

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """模擬推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        # 模擬推論時間
        latency = self.latency_base + random.uniform(-self.latency_variance, self.latency_variance)
        latency += len(prompt) * 0.001  # 根據輸入長度調整
        latency += max_tokens * 0.002  # 根據輸出長度調整
        latency = max(0.1, latency)  # 最小延遲

        # 等待模擬的延遲時間
        time.sleep(min(latency, 2.0))  # 最多等待 2 秒

        end_time = time.time()
        actual_latency = end_time - start_time

        # 模擬 token 數量
        input_tokens = len(prompt.split())
        output_tokens = random.randint(50, max_tokens)

        # 更新指標
        self.metrics.add_measurement(actual_latency, input_tokens, output_tokens)

        # 生成模擬輸出
        output = f"// Mock output for: {prompt[:50]}...\n"
        output += f"// Generated {output_tokens} tokens\n"
        output += "module mock_design(input clk, input rst, output [7:0] result);\n"
        output += "  // Implementation would go here\n"
        output += "endmodule\n"

        return GenerationResult(
            output=output,
            latency=actual_latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def get_metrics(self) -> Dict[str, Any]:
        """獲取評估指標"""
        stats = self.metrics.get_statistics()
        lat_stats = stats.get('latency', {})

        return {
            'total_requests': len(self.metrics.latencies),
            'successful_requests': len(self.metrics.latencies),
            'failed_requests': 0,
            'mean_latency': lat_stats.get('mean', 0),
            'median_latency': lat_stats.get('median', 0),
            'p95_latency': lat_stats.get('p95', 0),
            'p99_latency': lat_stats.get('p99', 0),
            'throughput': stats.get('throughput', 0),
            'total_input_tokens': sum(self.metrics.input_tokens),
            'total_output_tokens': sum(self.metrics.output_tokens),
        }

    def cleanup(self) -> None:
        """清理資源"""
        self._initialized = False
        print("✓ 模擬評估器已清理")
