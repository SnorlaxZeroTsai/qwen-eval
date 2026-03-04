"""
AWS Bedrock 評估器
"""

import json
import time
from typing import Dict, Any
import boto3
from .base import BaseEvaluator, GenerationResult
from .metrics import CostMetrics

class BedrockEvaluator(BaseEvaluator):
    """AWS Bedrock API 評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bedrock_config = config.get('deployment', {}).get('bedrock', {})
        self.region = self.bedrock_config.get('region', 'us-east-1')
        self.model_id = self.bedrock_config.get('model_id', 'qwen-qwen2.5-coder-32b-instruct')

        # 初始化 Bedrock client
        self.client = boto3.client('bedrock-runtime', region_name=self.region)

        # 成本追蹤
        self.cost_metrics = CostMetrics(
            deployment_type='bedrock',
            input_price_per_1k=0.0015,  # 假設價格
            output_price_per_1k=0.004,
        )

    def load_model(self) -> None:
        """Bedrock 不需要預先載入模型"""
        # 驗證連線
        try:
            # 發送一個小請求測試連線
            test_response = self.client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "prompt": "test",
                    "max_tokens": 1,
                })
            )
            print("✓ Bedrock 連線成功")
        except Exception as e:
            print(f"✗ Bedrock 連線失敗: {e}")
            raise

        self._initialized = True
        print("✓ Bedrock 評估器初始化完成")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        try:
            # 構建請求 body
            # 注意：不同模型的請求格式可能不同，這裡以 Qwen 為例
            request_body = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": kwargs.get('temperature', 0.7),
            }

            response = self.client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(request_body)
            )

            end_time = time.time()
            latency = end_time - start_time

            # 解析回應
            response_body = json.loads(response['body'].read())

            # 提取 token 數量（如果 API 返回）
            input_tokens = response_body.get('prompt_tokens', 0)
            output_tokens = response_body.get('completion_tokens', 0)

            # 更新成本追蹤
            self.cost_metrics.input_tokens += input_tokens
            self.cost_metrics.output_tokens += output_tokens

            return GenerationResult(
                output=response_body.get('completion', ''),
                latency=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except Exception as e:
            end_time = time.time()
            return GenerationResult(
                output='',
                latency=end_time - start_time,
                input_tokens=0,
                output_tokens=0,
                error=str(e)
            )

    def get_metrics(self) -> Dict[str, Any]:
        """獲取評估指標"""
        cost_info = self.cost_metrics.get_total_cost()

        return {
            'total_input_tokens': self.cost_metrics.input_tokens,
            'total_output_tokens': self.cost_metrics.output_tokens,
            'total_cost': cost_info.get('total', 0),
            'input_cost': cost_info.get('input', 0),
            'output_cost': cost_info.get('output', 0),
        }

    def cleanup(self) -> None:
        """清理資源"""
        # Bedrock 不需要清理
        self._initialized = False
